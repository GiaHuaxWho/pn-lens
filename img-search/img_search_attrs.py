"""Sinh vector câu mô tả đặc điểm túi (1 lần) bằng CLIP của fidx cho img_search_vision.py op=attributes.

Chạy lại khi sửa PROMPTS:
  "D:\\Work\\Gemini\\Terrible Mouse\\Claude\\footage-indexer\\.venv\\Scripts\\python.exe" img_search_attrs.py <ra.npz>
Khóa trùng với GLOSSARY trong img-search.py.
"""
import sys
from pathlib import Path

PROMPTS = {
    "type": {
        "tote": ["a leather tote bag with two handles", "a large open tote handbag"],
        "crossbody": ["a small crossbody bag with a long strap"],
        "bucket": ["a leather bucket bag with drawstring"],
        "baguette": ["a slim baguette shoulder bag"],
        "hobo": ["a crescent shaped hobo shoulder bag"],
        "backpack": ["a leather backpack"],
        "handbag": ["a structured top handle handbag with a flap"],
        "boston": ["a boston bowling duffle handbag with zipper"],
    },
    "texture": {
        "pebbled": ["pebbled grain leather texture close up", "grainy litchi leather surface"],
        "smooth": ["smooth plain leather surface close up"],
        "suede": ["suede fabric surface close up"],
        "croc": ["crocodile embossed leather close up"],
        "woven": ["woven braided leather strips close up"],
        "quilted": ["quilted stitched leather close up"],
    },
    "softness": {
        "soft": ["a soft slouchy unstructured leather bag"],
        "structured": ["a stiff structured boxy leather bag"],
    },
    "detail": {
        "pleated": ["a bag with gathered pleated folded sides"],
        "clasp": ["a bag with a metal clasp lock on the front"],
        "flap": ["a bag with a front flap closure"],
        "drawstring": ["a bag with a drawstring closure"],
        "plain": ["a plain open top bag without hardware"],
    },
    "color": {
        "black": ["a black leather bag"], "brown": ["a brown leather bag"], "beige": ["a cream beige leather bag"],
        "grey": ["a grey leather bag"], "burgundy": ["a burgundy wine red leather bag"], "green": ["a green leather bag"],
        "blue": ["a navy blue leather bag"], "red": ["a bright red leather bag"], "white": ["a white leather bag"],
        "yellow": ["a yellow leather bag"], "pink": ["a pink leather bag"], "orange": ["an orange leather bag"],
    },
}

if __name__ == "__main__":
    import numpy as np
    from footage_indexer.clip import ClipModel
    rows = [(g, k, t) for g, ks in PROMPTS.items() for k, ts in ks.items() for t in ts]
    vec = ClipModel(cache_dir=str(Path.home() / ".cache" / "fidx" / "models")).embed_texts([f"a photo of {t}" for _, _, t in rows])
    np.savez(sys.argv[1], vec=vec, group=np.array([r[0] for r in rows]), key=np.array([r[1] for r in rows]))
    print(len(rows), vec.shape)
