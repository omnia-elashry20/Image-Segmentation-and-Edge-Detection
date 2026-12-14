from pathlib import Path
import json
import csv
import numpy as np
import cv2
from PIL import Image, ImageDraw

cv2.setNumThreads(1)


def find_project_folder():
    try:
        start = Path(__file__).resolve().parent
    except NameError:
        start = Path.cwd()
    options = [
        start,
        Path.cwd(),
        Path.cwd().parent,
        Path.cwd() / "CV_Image_Segmentation_Edge_Detection_Project_FINAL_CLEAN",
        Path.cwd() / "CV_Image_Segmentation_Edge_Detection_Project_NO_PANDAS",
        Path.cwd() / "CV_Image_Segmentation_Edge_Detection_Project_FIXED",
        Path.cwd() / "CV_Image_Segmentation_Edge_Detection_Project",
        Path.cwd() / "CV_Image_Segmentation_Edge_Detection_Project (1)",
    ]
    for folder in options:
        if (folder / "images").exists():
            return folder.resolve()
    raise FileNotFoundError("The images folder was not found. Open the project folder in VS Code and run again.")


PROJECT = find_project_folder()
IMG_DIR = PROJECT / "images"
OUT_DIR = PROJECT / "results"
OUT_DIR.mkdir(exist_ok=True)


def list_images():
    paths = []
    for pattern in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
        paths.extend(IMG_DIR.glob(pattern))
    return sorted(set(paths))


def read_rgb(path, max_side=140):
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        raise ValueError(f"Could not read image: {path}")
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return img


def save_rgb(path, img):
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path, quality=90)


def normalize_u8(arr):
    arr = arr.astype(np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    return ((arr - mn) / (mx - mn) * 255).astype(np.uint8)


def kmeans_segmentation(img, k):
    h, w = img.shape[:2]
    pixels = img.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    compactness, labels, centers = cv2.kmeans(pixels, k, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    labels = labels.flatten()
    centers = np.uint8(centers)
    segmented = centers[labels].reshape((h, w, 3))
    return segmented, labels.reshape(h, w), float(compactness / max(1, len(pixels)))


def agglomerative_labels(features, distance_threshold=0.28, min_clusters=3):
    n = features.shape[0]
    clusters = {i: [i] for i in range(n)}
    centroids = {i: features[i].copy() for i in range(n)}
    next_id = n
    while len(clusters) > min_clusters:
        ids = list(clusters.keys())
        values = np.vstack([centroids[i] for i in ids])
        diff = values[:, None, :] - values[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=2))
        np.fill_diagonal(dist, np.inf)
        flat = int(np.argmin(dist))
        i_pos, j_pos = np.unravel_index(flat, dist.shape)
        if float(dist[i_pos, j_pos]) > distance_threshold:
            break
        a, b = ids[i_pos], ids[j_pos]
        merged = clusters[a] + clusters[b]
        clusters[next_id] = merged
        centroids[next_id] = features[merged].mean(axis=0)
        del clusters[a]
        del clusters[b]
        del centroids[a]
        del centroids[b]
        next_id += 1
    labels = np.zeros(n, dtype=np.int32)
    for new_label, members in enumerate(clusters.values()):
        labels[members] = new_label
    return labels


def label_boundaries(labels):
    boundaries = np.zeros(labels.shape, dtype=bool)
    boundaries[:-1, :] |= labels[:-1, :] != labels[1:, :]
    boundaries[1:, :] |= labels[:-1, :] != labels[1:, :]
    boundaries[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    boundaries[:, 1:] |= labels[:, :-1] != labels[:, 1:]
    return boundaries


def agglomerative_segmentation(img, distance_threshold=0.28):
    h0, w0 = img.shape[:2]
    small_size = 12
    small = cv2.resize(img, (small_size, small_size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32) / 255.0
    yy, xx = np.indices((small_size, small_size))
    spatial = np.c_[yy.ravel() / small_size, xx.ravel() / small_size].astype(np.float32) * 0.30
    features = np.c_[lab, spatial]
    labels_small = agglomerative_labels(features, distance_threshold=distance_threshold, min_clusters=3).reshape(small_size, small_size)
    cluster_count = int(labels_small.max() + 1)
    segmented_small = np.zeros_like(small)
    for label_id in range(cluster_count):
        mask = labels_small == label_id
        if mask.any():
            segmented_small[mask] = small[mask].mean(axis=0)
    labels = cv2.resize(labels_small.astype(np.int16), (w0, h0), interpolation=cv2.INTER_NEAREST)
    segmented = cv2.resize(segmented_small, (w0, h0), interpolation=cv2.INTER_NEAREST)
    boundaries = label_boundaries(labels)
    overlay = img.copy()
    overlay[boundaries] = [255, 0, 0]
    return segmented, overlay, labels, cluster_count, float(boundaries.mean())


def edge_detection(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    sx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    sobel_magnitude = np.sqrt(sx * sx + sy * sy)
    sobel_u8 = normalize_u8(sobel_magnitude)
    _, sobel_map = cv2.threshold(sobel_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
    prewitt_y = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], np.float32)
    px = cv2.filter2D(blur.astype(np.float32), -1, prewitt_x)
    py = cv2.filter2D(blur.astype(np.float32), -1, prewitt_y)
    prewitt_magnitude = np.sqrt(px * px + py * py)
    prewitt_u8 = normalize_u8(prewitt_magnitude)
    _, prewitt_map = cv2.threshold(prewitt_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    median_value = float(np.median(blur))
    low = int(max(0, 0.66 * median_value))
    high = int(min(255, 1.33 * median_value))
    if high <= low:
        high = min(255, low + 30)
    canny = cv2.Canny(blur, low, high)
    outputs = {
        "gray": gray,
        "sobel_mag": sobel_u8,
        "sobel_thresh": sobel_map,
        "prewitt_mag": prewitt_u8,
        "prewitt_thresh": prewitt_map,
        "canny": canny,
    }
    metrics = {
        "sobel_edge_density": float((sobel_map > 0).mean()),
        "prewitt_edge_density": float((prewitt_map > 0).mean()),
        "canny_edge_density": float((canny > 0).mean()),
        "sobel_mean_magnitude": float(sobel_magnitude.mean()),
        "prewitt_mean_magnitude": float(prewitt_magnitude.mean()),
        "canny_low": low,
        "canny_high": high,
    }
    return outputs, metrics


def make_grid(images, titles, out_path, cell=(190, 170), title_h=24):
    cols = min(5, len(images))
    rows = (len(images) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell[0], rows * cell[1]), "white")
    draw = ImageDraw.Draw(canvas)
    for idx, (image, title) in enumerate(zip(images, titles)):
        item = Image.fromarray(image).convert("RGB")
        item.thumbnail((cell[0] - 8, cell[1] - title_h - 8), Image.LANCZOS)
        col, row = idx % cols, idx // cols
        x = col * cell[0] + (cell[0] - item.width) // 2
        y = row * cell[1] + title_h + (cell[1] - title_h - item.height) // 2
        draw.text((col * cell[0] + 6, row * cell[1] + 4), title, fill=(0, 0, 0))
        canvas.paste(item, (x, y))
    canvas.save(out_path, quality=90)


def write_csv(rows, path):
    headers = []
    for row in rows:
        for key in row:
            if key not in headers:
                headers.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def process_all_images():
    rows = []
    image_paths = list_images()
    if not image_paths:
        raise FileNotFoundError(f"No images found in: {IMG_DIR}")
    for image_path in image_paths:
        image_name = image_path.stem
        category = "object_shape" if image_name.startswith("object") or image_name.startswith("ob") else "edge_boundary"
        img = read_rgb(image_path)
        folder = OUT_DIR / image_name
        folder.mkdir(parents=True, exist_ok=True)
        save_rgb(folder / "original.jpg", img)
        row = {"image": image_path.name, "category": category}
        km_images = [img]
        km_titles = ["Original"]
        for k in [2, 3, 4, 5]:
            segmented, labels, compactness = kmeans_segmentation(img, k)
            save_rgb(folder / f"kmeans_k{k}.jpg", segmented)
            Image.fromarray(normalize_u8(labels)).save(folder / f"kmeans_k{k}_labels.png")
            km_images.append(segmented)
            km_titles.append(f"K-Means k={k}")
            row[f"k{k}_compactness_per_pixel"] = compactness
        make_grid(km_images, km_titles, folder / "kmeans_comparison.png")
        segmented, overlay, labels, clusters, boundary_ratio = agglomerative_segmentation(img)
        save_rgb(folder / "agglomerative_segmented.jpg", segmented)
        save_rgb(folder / "agglomerative_boundaries_overlay.jpg", overlay)
        Image.fromarray(normalize_u8(labels)).save(folder / "agglomerative_labels.png")
        make_grid([img, segmented, overlay], ["Original", "Agglomerative", "Boundaries"], folder / "agglomerative_comparison.png")
        row["agg_clusters"] = clusters
        row["agg_distance_threshold"] = 0.28
        row["agg_boundary_ratio"] = boundary_ratio
        edge_outputs, edge_metrics = edge_detection(img)
        for key, output in edge_outputs.items():
            Image.fromarray(output).save(folder / f"{key}.png")
        make_grid(
            [img, edge_outputs["sobel_mag"], edge_outputs["sobel_thresh"], edge_outputs["prewitt_mag"], edge_outputs["prewitt_thresh"], edge_outputs["canny"]],
            ["Original", "Sobel mag", "Sobel map", "Prewitt mag", "Prewitt map", "Canny"],
            folder / "edge_detection_comparison.png",
        )
        row.update(edge_metrics)
        rows.append(row)
    write_csv(rows, PROJECT / "metrics_summary.csv")
    with open(PROJECT / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"Processing completed successfully for {len(rows)} images.")
    print(f"Results folder: {OUT_DIR}")
    print(f"Metrics file: {PROJECT / 'metrics_summary.csv'}")
    return rows


if __name__ == "__main__":
    process_all_images()