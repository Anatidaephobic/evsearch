import AppKit
import CoreFoundation
import CoreGraphics
import Darwin
import Foundation
import IOKit.ps
import PDFKit
import Vision
import WebKit

private typealias JSONObject = [String: Any]
private let viewport = CGRect(x: 0, y: 0, width: 1280, height: 900)
private let maxHTMLBytes = 2 * 1024 * 1024
private let defaultPDFRenderEdge = 1600
private let maxPDFRenderEdge = 2048
private let maxPDFPixelsPerPoint: CGFloat = 2  // 144 DPI at 72 points per inch.
private let pdfPaintedPathThreshold = 8

private enum HelperError: LocalizedError {
    case invalid(String)
    case timeout

    var errorDescription: String? {
        switch self {
        case .invalid(let message): message
        case .timeout: "HTML render timed out"
        }
    }
}

private func repairUTF16(_ text: String) -> String {
    String(decoding: text.utf16, as: UTF16.self)
}

private func jsonLine(_ result: JSONObject) throws -> Data {
    // Foundation can raise an Objective-C exception on invalid JSON values.
    guard JSONSerialization.isValidJSONObject(result) else {
        throw HelperError.invalid("invalid JSON response")
    }
    return try JSONSerialization.data(withJSONObject: result) + Data([0x0A])
}

private func emit(_ result: JSONObject) throws {
    try FileHandle.standardOutput.write(contentsOf: jsonLine(result))
}

private func diagnose(_ message: String) {
    try? FileHandle.standardError.write(contentsOf: Data((message + "\n").utf8))
}

private func checkedPath(_ path: String) throws -> String {
    guard !path.isEmpty, !path.contains("\0") else { throw HelperError.invalid("invalid file path") }
    return path
}

private func localFile(_ path: String, maxSize: Int? = nil) throws -> URL {
    let path = try checkedPath(path)
    var info = stat()
    guard lstat(path, &info) == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    guard info.st_flags & UInt32(SF_DATALESS) == 0 else { throw HelperError.invalid("refusing dataless file") }
    guard info.st_mode & S_IFMT == S_IFREG else { throw HelperError.invalid("expected a local regular file") }
    if let maxSize, info.st_size > maxSize { throw HelperError.invalid("HTML file size exceeds \(maxSize) bytes") }
    return URL(fileURLWithPath: path, isDirectory: false)
}

private func telemetry() -> JSONObject {
    let process = ProcessInfo.processInfo
    let thermal: String = switch process.thermalState {
    case .nominal: "nominal"
    case .fair: "fair"
    case .serious: "serious"
    case .critical: "critical"
    @unknown default: "serious"
    }
    let powerInfo = IOPSCopyPowerSourcesInfo()?.takeRetainedValue()
    let power = powerInfo.flatMap { IOPSGetProvidingPowerSourceType($0)?.takeUnretainedValue() }
    let anyInput = CGEventType(rawValue: UInt32.max)!  // kCGAnyInputEventType is a C cast macro.
    let idle = CGEventSource.secondsSinceLastEventType(.combinedSessionState, eventType: anyInput)
    // getloadavg is a system-wide one-minute proxy, not an instantaneous per-PID measurement.
    var load: Double = 0
    let hasLoad = getloadavg(&load, 1) == 1 && load.isFinite && load >= 0
    return [
        "thermal_state": thermal, "low_power": process.isLowPowerModeEnabled,
        "on_battery": power.map { ($0 as String) == kIOPSBatteryPowerValue } ?? false,
        "hid_idle_seconds": idle >= 0 && idle < Double.greatestFiniteMagnitude ? idle as Any : NSNull(),
        "non_self_cpu_load": hasLoad ? load as Any : NSNull(), "num_cores": process.activeProcessorCount,
    ]
}

private func preflight(_ paths: [String]) throws -> JSONObject {
    var results: [String: JSONObject] = [:]
    for path in paths {
        _ = try checkedPath(path)
        // Advisory permission check first; don't try to open paths already denied.
        if access(path, R_OK | X_OK) != 0 {
            results[path] = ["readable": false, "errno": Int(errno)]
        } else if let directory = opendir(path) {
            closedir(directory)
            results[path] = ["readable": true, "errno": NSNull()]
        } else {
            results[path] = ["readable": false, "errno": Int(errno)]
        }
    }
    return ["results": results]
}

private func ocr(_ path: String, level: String = "fast") throws -> JSONObject {
    guard level == "fast" || level == "accurate" else {
        throw HelperError.invalid("OCR level must be fast or accurate")
    }
    let url = try localFile(path)
    let request = VNRecognizeTextRequest()
    // Accurate recognition can stall on macOS 27; keep it opt-in.
    request.recognitionLevel = (level == "accurate" ? .accurate : .fast)
    try VNImageRequestHandler(url: url).perform([request])
    let lines = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
    return ["text": lines.joined(separator: "\n"), "lines": lines]
}

private func pdfDocument(_ path: String) throws -> PDFDocument {
    let url = try localFile(path)
    guard let document = PDFDocument(url: url) else {
        throw HelperError.invalid("could not open PDF")
    }
    guard !document.isLocked else { throw HelperError.invalid("PDF is password protected") }
    return document
}

private func withPDFPage<T>(path: String, pageNumber: Int, _ body: (PDFPage) throws -> T) throws -> T {
    let document = try pdfDocument(path)
    guard pageNumber >= 1, pageNumber <= document.pageCount,
          let page = document.page(at: pageNumber - 1) else {
        throw HelperError.invalid("page_number out of range (PDF has \(document.pageCount) pages)")
    }
    // Hold the document while PDFKit/CoreGraphics use its backing PDF data.
    return try withExtendedLifetime(document) { try body(page) }
}

private func hasPDFArtwork(_ page: CGPDFPage) -> Bool {
    // Best-effort routing hint, not semantic layout analysis. Look at painted
    // operators (not shared resources), without allocating a page bitmap.
    guard let table = CGPDFOperatorTableCreate() else { return false }
    defer { CGPDFOperatorTableRelease(table) }
    let content = CGPDFContentStreamCreateWithPage(page)
    defer { CGPDFContentStreamRelease(content) }

    for op in ["Do", "EI", "sh"] {  // Image/form, inline image, shading.
        CGPDFOperatorTableSetCallback(table, op) { scanner, info in
            info?.assumingMemoryBound(to: Int.self).pointee = pdfPaintedPathThreshold
            CGPDFScannerStop(scanner)
        }
    }
    for op in ["S", "s", "f", "F", "f*", "B", "B*", "b", "b*"] {
        CGPDFOperatorTableSetCallback(table, op) { scanner, info in
            guard let count = info?.assumingMemoryBound(to: Int.self) else { return }
            count.pointee += 1
            if count.pointee >= pdfPaintedPathThreshold { CGPDFScannerStop(scanner) }
        }
    }
    var count = 0
    withUnsafeMutablePointer(to: &count) { pointer in
        let scanner = CGPDFScannerCreate(content, table, pointer)
        defer { CGPDFScannerRelease(scanner) }
        _ = CGPDFScannerScan(scanner)
    }
    return count >= pdfPaintedPathThreshold
}

private func renderPDFPage(_ page: CGPDFPage, pageNumber: Int, outDir: String, maxEdge: Int) throws -> String {
    let output = URL(fileURLWithPath: try checkedPath(outDir), isDirectory: true)
    let bounds = page.getBoxRect(.cropBox).intersection(page.getBoxRect(.mediaBox))
    guard [bounds.minX, bounds.minY, bounds.maxX, bounds.maxY, bounds.width, bounds.height].allSatisfy(\.isFinite),
          bounds.width > 0, bounds.height > 0 else {
        throw HelperError.invalid("invalid PDF page bounds")
    }
    let rotated = page.rotationAngle % 180 != 0
    let width = rotated ? bounds.height : bounds.width
    let height = rotated ? bounds.width : bounds.height
    let limit = CGFloat(min(maxEdge, maxPDFRenderEdge))
    let scale = min(maxPDFPixelsPerPoint, limit / max(width, height))
    let pixelsWide = max(1, Int(min(limit, ceil(width * scale))))
    let pixelsHigh = max(1, Int(min(limit, ceil(height * scale))))
    guard let context = CGContext(data: nil, width: pixelsWide, height: pixelsHigh, bitsPerComponent: 8,
                                  bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
        throw HelperError.invalid("could not create PDF page bitmap")
    }
    let rect = CGRect(x: 0, y: 0, width: pixelsWide, height: pixelsHigh)
    context.setFillColor(CGColor(gray: 1, alpha: 1))
    context.fill(rect)
    // CoreGraphics' page transform handles crop offsets and rotation but does
    // not upscale. Map in page points first, then scale explicitly to pixels.
    let pageRect = CGRect(x: 0, y: 0, width: width, height: height)
    context.scaleBy(x: scale, y: scale)
    context.concatenate(page.getDrawingTransform(.cropBox, rect: pageRect, rotate: 0, preserveAspectRatio: true))
    context.clip(to: bounds)
    context.drawPDFPage(page)
    guard let image = context.makeImage(),
          let png = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]) else {
        throw HelperError.invalid("could not encode PDF page as PNG")
    }

    try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
    let destination = output.appendingPathComponent("page-\(pageNumber)-\(UUID().uuidString).png")
    try png.write(to: destination, options: .atomic)
    return destination.path
}

@MainActor
private final class PageLoad: NSObject, WKNavigationDelegate {
    let file: URL
    var result: Result<Void, Error>?
    private var admitted = false

    init(file: URL) { self.file = file.standardizedFileURL }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping @MainActor (WKNavigationActionPolicy) -> Void) {
        // Only the initial top-level local file is navigable. Subresource reads
        // remain subject to the read-access root and WebKit's content rules.
        let allow = !admitted && action.targetFrame?.isMainFrame == true
            && action.request.url?.standardizedFileURL == file
        admitted = admitted || allow
        decisionHandler(allow ? .allow : .cancel)
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) { result = .success(()) }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        result = .failure(error)
    }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        result = .failure(error)
    }
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        result = .failure(HelperError.invalid("WebKit content process terminated"))
    }
}

private struct RenderDeadline {
    let end: TimeInterval

    init(timeout: Double) { end = ProcessInfo.processInfo.systemUptime + timeout }

    func check() throws {
        guard ProcessInfo.processInfo.systemUptime < end else { throw HelperError.timeout }
    }

    @MainActor
    func wait<T>(_ result: () -> Result<T, Error>?) throws -> T {
        while true {
            let remaining = end - ProcessInfo.processInfo.systemUptime
            guard remaining > 0 else { throw HelperError.timeout }
            if let result = result() { return try result.get() }
            // WebKit callbacks must run on the main thread, including in stdio mode.
            CFRunLoopRunInMode(.defaultMode, remaining, true)
        }
    }
}

private func completed<T>(_ value: T?, _ error: Error?) -> Result<T, Error> {
    if let error { return .failure(error) }
    if let value { return .success(value) }
    return .failure(HelperError.invalid("WebKit returned no result"))
}

@MainActor
private func renderHTML(path: String, outDir: String, maxViewports: Int, timeout: Double) throws -> JSONObject {
    guard maxViewports > 0 else { throw HelperError.invalid("max_viewports must be positive") }
    guard timeout.isFinite, timeout > 0 else { throw HelperError.invalid("timeout must be positive and finite") }
    let deadline = RenderDeadline(timeout: min(timeout, 3.0))
    let file = try localFile(path, maxSize: maxHTMLBytes)
    let output = URL(fileURLWithPath: try checkedPath(outDir), isDirectory: true)
    var images: [String] = []
    do {
        try deadline.check()
        NSApplication.shared.setActivationPolicy(.prohibited)
        let manager = FileManager.default
        let scratch = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try manager.createDirectory(at: scratch, withIntermediateDirectories: false)
        defer { try? manager.removeItem(at: scratch) }
        guard let store = WKContentRuleListStore(url: scratch) else {
            throw HelperError.invalid("could not open a temporary WebKit rule store")
        }
        let rules: [JSONObject] = ["http", "https", "ws", "wss"].map {
            ["trigger": ["url-filter": "^\($0)://.*"], "action": ["type": "block"]]
        }
        let json = String(decoding: try JSONSerialization.data(withJSONObject: rules), as: UTF8.self)
        var compiled: Result<WKContentRuleList, Error>?
        store.compileContentRuleList(forIdentifier: "block-network", encodedContentRuleList: json) {
            compiled = completed($0, $1)
        }
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        // In addition to the network-process rules, disable page scripts (e.g. WebRTC).
        // The helper can still run its own DOM scroll script in an isolated content world.
        configuration.defaultWebpagePreferences.allowsContentJavaScript = false
        configuration.userContentController.add(try deadline.wait { compiled })
        let webView = WKWebView(frame: viewport, configuration: configuration)
        let page = PageLoad(file: file)
        webView.navigationDelegate = page
        defer {
            webView.stopLoading()
            webView.navigationDelegate = nil
        }
        try deadline.check()
        guard webView.loadFileURL(file, allowingReadAccessTo: file.deletingLastPathComponent()) != nil else {
            throw HelperError.invalid("could not load local HTML")
        }
        try deadline.wait { page.result }
        try manager.createDirectory(at: output, withIntermediateDirectories: true)
        let snapshots = WKSnapshotConfiguration()
        snapshots.rect = viewport
        snapshots.snapshotWidth = NSNumber(value: Double(viewport.width))
        snapshots.afterScreenUpdates = true
        for index in 0..<min(maxViewports, 2) {
            try deadline.check()
            if index > 0 {
                var scrolled: Result<Bool, Error>?
                let script = """
                    (() => { const s = document.scrollingElement;
                    if (!s || s.scrollHeight <= innerHeight) return false;
                    window.scrollTo({top: innerHeight, behavior: 'instant'}); return scrollY > 0; })()
                    """
                webView.evaluateJavaScript(script, in: nil, in: .defaultClient) { result in
                    scrolled = result.map { $0 as? Bool ?? false }
                }
                if try !deadline.wait({ scrolled }) { break }
            }
            var snapshot: Result<NSImage, Error>?
            webView.takeSnapshot(with: snapshots) { snapshot = completed($0, $1) }
            let image = try deadline.wait { snapshot }
            guard let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil),
                  let png = NSBitmapImageRep(cgImage: cg).representation(using: .png, properties: [:]) else {
                throw HelperError.invalid("could not encode WebKit snapshot as PNG")
            }
            try deadline.check()
            let destination = output.appendingPathComponent("viewport-\(UUID().uuidString).png")
            try png.write(to: destination, options: .atomic)
            images.append(destination.path)
            try deadline.check()
        }
        return ["images": images, "timed_out": false]
    } catch HelperError.timeout {
        return ["images": images, "timed_out": true]
    }
}

private func string(_ request: JSONObject, _ key: String) throws -> String {
    guard let value = request[key] as? String else { throw HelperError.invalid("expected string \(key)") }
    return value
}

private func positiveInt(_ value: Any?, key: String) throws -> Int {
    guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
          let integer = number as? Int, integer > 0 else {
        throw HelperError.invalid("\(key) must be a positive integer")
    }
    return integer
}

@MainActor
private func dispatch(_ request: JSONObject) throws -> JSONObject {
    switch try string(request, "cmd") {
    case "ping": return ["pong": true]
    case "telemetry": return telemetry()
    case "preflight":
        guard let paths = request["paths"] as? [String] else { throw HelperError.invalid("expected paths array") }
        return try preflight(paths)
    case "ocr":
        let level = try request["level"] == nil ? "fast" : string(request, "level")
        return try ocr(string(request, "path"), level: level)
    case "render_html":
        guard let count = (request["max_viewports"] ?? 2) as? Int,
              let timeout = (request["timeout_sec"] ?? 3.0) as? Double else {
            throw HelperError.invalid("invalid max_viewports or timeout_sec")
        }
        return try renderHTML(path: string(request, "path"), outDir: string(request, "out_dir"),
                              maxViewports: count, timeout: timeout)
    case "pdf_page_count":
        return ["page_count": try pdfDocument(string(request, "path")).pageCount]
    case "extract_pdf_page":
        let number = try positiveInt(request["page_number"], key: "page_number")
        return try withPDFPage(path: string(request, "path"), pageNumber: number) { page in
            // PDFKit can bridge text containing unpaired UTF-16 surrogates. Repair
            // those code units with U+FFFD before passing the text to Foundation JSON.
            let text = repairUTF16(page.string ?? "")
            return ["page_number": number, "text": text,
                    "has_visual_layout": page.pageRef.map(hasPDFArtwork) ?? false]
        }
    case "render_pdf_page":
        let number = try positiveInt(request["page_number"], key: "page_number")
        let maxEdge = try positiveInt(request["max_edge"] ?? defaultPDFRenderEdge, key: "max_edge")
        let outDir = try string(request, "out_dir")
        return try withPDFPage(path: string(request, "path"), pageNumber: number) { page in
            guard let ref = page.pageRef else { throw HelperError.invalid("could not read PDF page") }
            return ["image": try renderPDFPage(ref, pageNumber: number, outDir: outDir, maxEdge: maxEdge)]
        }
    default: throw HelperError.invalid("unknown command")
    }
}

@MainActor
private func stdio() throws {
    while let line = readLine() {
        try autoreleasepool {
            var id: Any = NSNull()
            let response: JSONObject
            do {
                guard let request = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? JSONObject,
                      let requestID = request["id"] else { throw HelperError.invalid("expected request object with id") }
                id = requestID
                response = ["id": id, "ok": true, "result": try dispatch(request)]
            } catch {
                response = ["id": id, "ok": false, "error": error.localizedDescription]
            }
            let data: Data
            do {
                data = try jsonLine(response)
            } catch {
                // Encode before writing so one bad result cannot break the stream.
                data = try jsonLine(["id": id, "ok": false, "error": "could not encode helper response"])
            }
            // A broken stdout is a transport error, not another response to send.
            try FileHandle.standardOutput.write(contentsOf: data)
        }
    }
}

private func launch(_ args: ArraySlice<String>) throws -> Never {
    guard args.first == "--", let program = args.dropFirst().first else {
        throw HelperError.invalid("usage: exec -- <executable> [args...]")
    }
    let executable: String
    if program.contains("/") {
        executable = program
    } else {
        let path = ProcessInfo.processInfo.environment["PATH"] ?? "/usr/bin:/bin"
        guard let found = path.components(separatedBy: ":").map({ ($0.isEmpty ? "." : $0) + "/" + program })
            .first(where: { access($0, X_OK) == 0 }) else {
            throw HelperError.invalid("executable not found: \(program)")
        }
        executable = found
    }
    // Retain the signed bundle as the launchd job and responsible parent rather
    // than replacing its executable with Python's (a distinct TCC identity).
    let child = Process()
    child.executableURL = URL(fileURLWithPath: executable)
    child.arguments = Array(args.dropFirst(2))
    try child.run()
    let pid = child.processIdentifier
    let forwarding = [SIGTERM, SIGINT, SIGHUP].map { number in
        signal(number, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: number, queue: .global())
        source.setEventHandler { _ = kill(pid, number) }
        source.resume()
        return source
    }
    child.waitUntilExit()
    forwarding.forEach { $0.cancel() }
    exit(child.terminationReason == .exit ? child.terminationStatus : 128 + child.terminationStatus)
}

@MainActor
private func run(_ args: [String]) throws {
    if args.first == "exec" { try launch(args.dropFirst()) }
    // Keep the helper from materializing a placeholder that changes after lstat.
    guard setiopolicy_np(IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES, IOPOL_SCOPE_PROCESS,
                         IOPOL_MATERIALIZE_DATALESS_FILES_OFF) == 0 else {
        throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }
    switch args.first {
    case "stdio" where args.count == 1: try stdio()
    case "telemetry" where args.count == 1: try emit(telemetry())
    case "preflight" where args.count >= 2: try emit(preflight(Array(args.dropFirst())))
    case "ocr":
        if args.count == 2 {
            try emit(ocr(args[1]))
        } else if args.count == 4, args[2] == "--level" {
            try emit(ocr(args[1], level: args[3]))
        } else {
            throw HelperError.invalid("usage: ocr <image_path> [--level fast|accurate]")
        }
    case "render-html" where args.count >= 3:
        var request: JSONObject = ["cmd": "render_html", "path": args[1], "out_dir": args[2]]
        var index = 3
        while index + 1 < args.count {
            switch args[index] {
            case "--max-viewports":
                guard let count = Int(args[index + 1]) else { throw HelperError.invalid("invalid --max-viewports") }
                request["max_viewports"] = count
            case "--timeout":
                guard let timeout = Double(args[index + 1]) else { throw HelperError.invalid("invalid --timeout") }
                request["timeout_sec"] = timeout
            default: throw HelperError.invalid("unknown render-html option: \(args[index])")
            }
            index += 2
        }
        guard index == args.count else { throw HelperError.invalid("missing value for \(args[index])") }
        try emit(dispatch(request))
    default:
        throw HelperError.invalid("usage: EvsearchHelper telemetry|preflight|ocr|render-html|stdio|exec")
    }
}

do {
    try run(Array(CommandLine.arguments.dropFirst()))
} catch {
    diagnose("EvsearchHelper: \(error.localizedDescription)")
    exit(EXIT_FAILURE)
}
