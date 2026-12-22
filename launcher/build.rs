//! On Windows, builds the evsearch icon and name into the program. GPUI takes the window icon
//! from the program's first icon resource, so without this the title bar, taskbar and Alt+Tab
//! show a blank default icon, and Task Manager lists it as evsearch-launcher.exe.

fn main() {
    println!("cargo:rerun-if-changed=assets/icon/evsearch.ico");
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(windows)]
    {
        let mut resource = winresource::WindowsResource::new();
        resource.set_icon("assets/icon/evsearch.ico");
        resource.set("FileDescription", "evsearch");
        resource.set("ProductName", "evsearch");
        if let Err(err) = resource.compile() {
            panic!("couldn't build the icon into the program: {err}");
        }
    }
}
