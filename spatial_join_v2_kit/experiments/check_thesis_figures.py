"""Self-check thesis PNG readability, resolution, DPI, and Chinese font coverage."""
from __future__ import annotations
import argparse
from pathlib import Path
from PIL import Image
import matplotlib.font_manager as fm

def detect_chinese_font():
    preferred = ("SimHei", "Noto Sans CJK SC", "Noto Sans SC", "WenQuanYi Micro Hei", "Microsoft YaHei", "STSong")
    fonts = {}
    for path in fm.findSystemFonts():
        try:
            fonts[fm.FontProperties(fname=path).get_name()] = path
        except Exception:
            continue
    for name in preferred:
        if name in fonts:
            return name, fonts[name]
    return None, None

def check_font_coverage():
    name, path = detect_chinese_font()
    if path is None:
        raise SystemExit("no supported Chinese font found")
    try:
        from matplotlib.ft2font import FT2Font
        cmap = FT2Font(path).get_charmap()
        required = "中文标题坐标轴图例流程校准风险检索"
        missing = [ch for ch in required if ord(ch) not in cmap]
        if missing:
            raise SystemExit(f"font {name} lacks Chinese glyphs: {missing}")
    except OSError as exc:
        raise SystemExit(f"cannot inspect font {name}: {exc}")
    return name

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    font_name = check_font_coverage()
    files = sorted(args.figure_dir.glob("*.png"))
    if not files:
        raise SystemExit("no PNG figures found")
    for path in files:
        with Image.open(path) as image:
            dpi = image.info.get("dpi", (0, 0))
            dpi_value = min(dpi) if isinstance(dpi, tuple) else dpi
            if dpi_value < 220:
                raise SystemExit(f"{path.name}: dpi {dpi_value} < 220")
            if image.width < 800 or image.height < 400:
                raise SystemExit(f"{path.name}: resolution too small")
            image.verify()
        print(f"[OK] {path.name} {Image.open(path).size} dpi>={dpi_value:.1f}")
    print(f"checked {len(files)} PNG figures; Chinese font coverage={font_name}")

if __name__ == "__main__":
    main()
