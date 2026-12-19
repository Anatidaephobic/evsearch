"""Rebuild the PNG and ICO files from the three SVGs. Needs: pip install cairosvg pillow
Run: python make_icons.py launcher/assets/icon"""
import io, sys, cairosvg
from PIL import Image
d = sys.argv[1]
def r(path, s):
    return Image.open(io.BytesIO(cairosvg.svg2png(url=path, output_width=s, output_height=s))).convert("RGBA")
app = f"{d}/evsearch.svg"; tray = f"{d}/evsearch-tray.svg"; tmpl = f"{d}/evsearch-tray-template.svg"
for s in (16, 24, 32, 48, 64, 128, 256, 512, 1024):
    r(app, s).save(f"{d}/evsearch-{s}.png", optimize=True)
for s in (16, 20, 24, 32, 40, 48):
    r(tray, s).save(f"{d}/evsearch-tray-{s}.png", optimize=True)
for s, name in ((18, "evsearch-tray-template.png"), (36, "evsearch-tray-template@2x.png")):
    r(tmpl, s).save(f"{d}/{name}", optimize=True)
def ico(src, sizes, out):
    ims = [r(src, s) for s in sizes]
    ims[-1].save(out, format="ICO", sizes=[(s, s) for s in sizes], append_images=ims[:-1])
ico(app, [16, 24, 32, 48, 64, 128, 256], f"{d}/evsearch.ico")
ico(tray, [16, 20, 24, 32, 40, 48], f"{d}/evsearch-tray.ico")
