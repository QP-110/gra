from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np


def _finalize_unit_vectors(emb: np.ndarray) -> np.ndarray:
    emb = emb.astype(np.float32)
    if not np.all(np.isfinite(emb)):
        raise ValueError("Encoded embeddings contain NaN or Inf.")
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Encoded embeddings contain zero-norm vectors.")
    return emb / norms


def encode_frozen(
    texts: list[str],
    model_name: str = "BAAI/bge-small-en-v1.5",
    cache_dir: str | Path = "data/cache_emb",
    batch_size: int = 128,
    device: str | None = None,
) -> tuple[np.ndarray, str]:
    """冻结预训练句向量编码（文本模态），带 SHA-256 磁盘缓存。"""
    payload = ("text:" + model_name + "\n" + "\n".join(texts)).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    cache_path = Path(cache_dir) / f"text_{digest}.npy"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return np.load(cache_path).astype(np.float32), digest

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    emb = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    emb = _finalize_unit_vectors(emb)
    np.save(cache_path, emb)
    return emb, digest


def encode_images_clip(
    image_paths: list[str],
    model_name: str = "openai/clip-vit-base-patch32",
    cache_dir: str | Path = "data/cache_emb",
    batch_size: int = 64,
    device: str | None = None,
) -> tuple[np.ndarray, str]:
    """冻结 CLIP 图像编码器（图片模态），输出 L2 归一化向量并缓存。"""
    payload = ("image:" + model_name + "\n" + "\n".join(image_paths)).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    cache_path = Path(cache_dir) / f"image_{digest}.npy"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return np.load(cache_path).astype(np.float32), digest

    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(dev).eval()

    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            imgs = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = processor(images=imgs, return_tensors="pt").to(dev)
            feats = model.get_image_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output
            feats = feats / feats.norm(dim=-1, keepdim=True)
            chunks.append(feats.cpu().numpy().astype(np.float32))

    emb = _finalize_unit_vectors(np.vstack(chunks))
    np.save(cache_path, emb)
    return emb, digest


def sample_video_keyframes(video_path: str, num_frames: int = 6):
    """使用 OpenCV 均匀抽取 num_frames 帧 RGB PIL.Image。"""
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        # 顺序回退读取全部帧
        all_frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            all_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        if not all_frames:
            raise ValueError(f"Empty video: {video_path}")
        idxs = np.linspace(0, len(all_frames) - 1, num_frames, dtype=int)
        return [Image.fromarray(all_frames[i]) for i in idxs]

    idxs = np.linspace(0, max(0, total - 1), num_frames, dtype=int)
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not frames:
        raise ValueError(f"Failed to decode frames from {video_path}")
    return frames


def encode_videos_clip(
    video_paths: list[str],
    num_frames: int = 6,
    model_name: str = "openai/clip-vit-base-patch32",
    cache_dir: str | Path = "data/cache_emb",
    device: str | None = None,
) -> tuple[np.ndarray, str]:
    """冻结 CLIP 视频关键帧均值池化编码（视频模态），输出 L2 归一化向量并缓存。"""
    payload = (f"video:{model_name}:f{num_frames}\n" + "\n".join(video_paths)).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    cache_path = Path(cache_dir) / f"video_{digest}.npy"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return np.load(cache_path).astype(np.float32), digest

    import torch
    from transformers import CLIPModel, CLIPProcessor

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(dev).eval()

    vecs: list[np.ndarray] = []
    with torch.no_grad():
        for vp in video_paths:
            frames = sample_video_keyframes(vp, num_frames=num_frames)
            inputs = processor(images=frames, return_tensors="pt").to(dev)
            feats = model.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            pooled = feats.mean(dim=0, keepdim=True)
            pooled = pooled / pooled.norm(dim=-1, keepdim=True)
            vecs.append(pooled.cpu().numpy().astype(np.float32))

    emb = _finalize_unit_vectors(np.vstack(vecs))
    np.save(cache_path, emb)
    return emb, digest


def encode_modality(
    modality: str,
    items: list[str],
    model_name: str | None = None,
    num_frames: int = 6,
    cache_dir: str | Path = "data/cache_emb",
    device: str | None = None,
) -> tuple[np.ndarray, str]:
    """按模态统一分派冻结编码器。"""
    if modality == "text":
        return encode_frozen(items, model_name=model_name or "BAAI/bge-small-en-v1.5", cache_dir=cache_dir, device=device)
    if modality == "image":
        return encode_images_clip(items, model_name=model_name or "openai/clip-vit-base-patch32", cache_dir=cache_dir, device=device)
    if modality == "video":
        return encode_videos_clip(items, num_frames=num_frames, model_name=model_name or "openai/clip-vit-base-patch32", cache_dir=cache_dir, device=device)
    raise ValueError(f"Unsupported modality: {modality}")
