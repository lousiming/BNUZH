"""
Universal Scene Graph Generation System

This script is a generic pipeline compatible with any RGB-D dataset following 
the standard directory structure defined in the documentation.

Features:
- Universal Dataset Loader (Configurable suffixes)
- Automatic Batch Processing
- Integrated AI Pipeline (YOLO + SAM + CLIP + VLM)
"""

import os
import sys
import json
import time
import base64
import torch
import yaml
import shutil
import logging
import argparse
import subprocess
import numpy as np
import open_clip
from io import BytesIO
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from PIL import Image, ImageDraw

# Progress bar
from tqdm import tqdm

# AI Models
from ultralytics import YOLO, SAM
from openai import OpenAI

# ==============================================================================
# CLASS: Logger Setup
# ==============================================================================
class LogManager:
    """Manages system logging configuration."""
    
    @staticmethod
    def setup_logger(name: str, log_file: Optional[Path] = None, level=logging.INFO):
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        logger = logging.getLogger(name)
        logger.setLevel(level)
        
        if logger.hasHandlers():
            logger.handlers.clear()

        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        logger.addHandler(sh)

        if log_file:
            fh = logging.FileHandler(log_file)
            fh.setFormatter(formatter)
            logger.addHandler(fh)
            
        return logger

# ==============================================================================
# CLASS: Configuration Loader
# ==============================================================================
class ConfigLoader:
    """Handles loading and parsing of the YAML configuration file."""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found at: {config_path}")
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            self._cfg = yaml.safe_load(f)
            
    @property
    def paths(self) -> Dict[str, str]: return self._cfg['paths']
    @property
    def models(self) -> Dict[str, str]: return self._cfg['models']
    @property
    def vlm(self) -> Dict[str, Any]: return self._cfg['vlm']
    @property
    def params(self) -> Dict[str, Any]: return self._cfg['params']
    @property
    def batch(self) -> Dict[str, Any]: return self._cfg['batch']
    @property
    def data_format(self) -> Dict[str, Any]: return self._cfg.get('data_format', {})

# ==============================================================================
# CLASS: Geometry Utilities
# ==============================================================================
class GeometryUtils:
    """Static utilities for 3D geometry calculations and file I/O."""

    @staticmethod
    def save_point_cloud_ply(points: np.ndarray, colors: np.ndarray, filename: str):
        if len(points) == 0: return
        header = (
            f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n"
            "property float x\nproperty float y\nproperty float z\n"
        )
        if colors is not None:
            header += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        header += "end_header\n"
        
        with open(filename, 'w') as f:
            f.write(header)
            for i in range(len(points)):
                p = points[i]
                c = colors[i] if colors is not None else [255, 255, 255]
                f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(c[0])} {int(c[1])} {int(c[2])}\n")

    @staticmethod
    def calculate_3d_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
        inter_min = np.maximum(box_a[:3], box_b[:3])
        inter_max = np.minimum(box_a[3:], box_b[3:])
        inter_dims = np.maximum(0, inter_max - inter_min)
        inter_vol = np.prod(inter_dims)
        vol_a = np.prod(box_a[3:] - box_a[:3])
        vol_b = np.prod(box_b[3:] - box_b[:3])
        union_vol = vol_a + vol_b - inter_vol
        if union_vol <= 0: return 0.0
        return float(inter_vol / union_vol)

    @staticmethod
    def project_depth_to_points(depth_t, color_np, intr, pose, mask, device):
        y, x = torch.where(mask)
        if len(y) < 10: return np.array([]), np.array([])
            
        z = depth_t[y, x]
        valid = (z > 0.1) & (z < 10.0) 
        z, x, y = z[valid], x[valid], y[valid]
        
        if len(z) < 10: return np.array([]), np.array([])
            
        colors = color_np[y.cpu().numpy(), x.cpu().numpy()]
        z, intr, pose = z.float(), intr.float(), pose.float()
        
        fx, fy, cx, cy = intr[0,0], intr[1,1], intr[0,2], intr[1,2]
        x_cam = (x - cx) * z / fx
        y_cam = -(y - cy) * z / fy 
        z_cam = -z                 
        
        cam_pts = torch.stack([x_cam, y_cam, z_cam, torch.ones_like(z)], dim=-1).float()
        world_pts = (pose @ cam_pts.T).T[:, :3]
        pts = world_pts.cpu().numpy()
        
        if len(pts) > 2000:
            idx = np.random.choice(len(pts), 2000, replace=False)
            pts, colors = pts[idx], colors[idx]
        return pts, colors

# ==============================================================================
# CLASS: VLM Agent
# ==============================================================================
class VLMAgent:
    def __init__(self, vlm_config: Dict[str, Any]):
        self.client = OpenAI(base_url=vlm_config["api_base"], api_key=vlm_config["api_key"])
        self.model_name = vlm_config["model_name"]
        self.params = vlm_config

    def _query_vlm(self, image_b64: str, prompt: str) -> str:
        try:
            res = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": [{"type": "text", "text": prompt}, 
                          {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}]}],
                max_tokens=self.params.get("max_tokens", 20),
                temperature=self.params.get("temperature", 0.1)
            )
            return res.choices[0].message.content.strip()
        except: return "unknown"

    def analyze_attributes(self, image_pil: Image.Image, label_name: str) -> Dict[str, str]:
        buf = BytesIO(); image_pil.save(buf, format="JPEG"); b64_img = base64.b64encode(buf.getvalue()).decode('utf-8')
        c_res = self._query_vlm(b64_img, f"Look at this {label_name}. What is its main color? Answer with just one word.")
        m_res = self._query_vlm(b64_img, f"Look at this {label_name}. What is it made of? Answer with just one word.")
        return {"color_analysis": c_res, "material": m_res}

# ==============================================================================
# CLASS: Universal Dataset Loader (Generic)
# ==============================================================================
class UniversalDataset:
    """
    A generic dataset loader that adapts to file suffixes defined in config.
    Expects structure: root/sequence/ [rgb_files, depth_files, pose_files]
    """
    
    def __init__(self, root_dir: str, sequence: str, config: ConfigLoader, stride: int = 1, end: int = -1):
        self.root = Path(root_dir) / sequence
        self.device = config.params["device"]
        self.fmt = config.data_format
        
        # 1. Image Size
        self.width = self.fmt.get("img_width", 640)
        self.height = self.fmt.get("img_height", 480)

        # 2. Scan Files
        if not self.root.exists():
            raise FileNotFoundError(f"Sequence directory not found: {self.root}")

        rgb_suffix = self.fmt.get("rgb_suffix", "-rgb.png")
        all_files = sorted(list(self.root.glob(f"*{rgb_suffix}")))
        
        # Extract Frame IDs
        self.frame_ids = [f.name.replace(rgb_suffix, "") for f in all_files]
        
        # Sort (try integer sort, fallback to string sort)
        try:
            self.frame_ids.sort(key=lambda x: int(x))
        except ValueError:
            self.frame_ids.sort()

        # Stride
        if end > 0: self.frame_ids = self.frame_ids[0:end:stride]
        else: self.frame_ids = self.frame_ids[::stride]
            
        self._load_intrinsics()

    def _load_intrinsics(self):
        """Loads intrinsics.txt if available, else uses config default."""
        intr_file = self.root / "intrinsics.txt"
        
        if intr_file.exists():
            try:
                # Expecting space-separated 4x4 or 3x3 matrix
                K = np.loadtxt(intr_file)
                if K.shape == (3, 3):
                    # Pad to 4x4
                    K_4x4 = np.eye(4)
                    K_4x4[:3, :3] = K
                    K = K_4x4
                self.intrinsics = torch.from_numpy(K).float().to(self.device)
                return
            except Exception as e:
                print(f"Warning: Failed to load intrinsics.txt, using default. Error: {e}")

        # Fallback: Default calculation (Assumes 90 deg FOV)
        hfov = np.deg2rad(90.0)
        fx = self.width / np.tan(hfov / 2.0) / 2.0
        vfov = 2.0 * np.arctan(np.tan(hfov / 2.0) * self.height / self.width)
        fy = self.height / np.tan(vfov / 2.0) / 2.0
        
        self.intrinsics = torch.tensor([
            [fx, 0.0, self.width/2, 0.0],
            [0.0, fy, self.height/2, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=torch.float32).to(self.device)

    def __getitem__(self, idx: int):
        fid = self.frame_ids[idx]
        rgb_s = self.fmt.get("rgb_suffix", "-rgb.png")
        depth_s = self.fmt.get("depth_suffix", "-depth.png")
        pose_s = self.fmt.get("pose_suffix", ".txt")

        # Load Color
        color = Image.open(self.root / f"{fid}{rgb_s}").convert("RGB").resize((self.width, self.height))
        
        # Load Depth
        depth = Image.open(self.root / f"{fid}{depth_s}")
        if depth.size != (self.width, self.height):
            depth = depth.resize((self.width, self.height), Image.NEAREST)
        
        # Load Pose
        pose_path = self.root / f"{fid}{pose_s}"
        pose = np.loadtxt(pose_path) if pose_path.exists() else np.eye(4)
        if np.isinf(pose).any(): pose = np.eye(4)
        
        return np.array(color), np.array(depth), self.intrinsics, pose, fid, color

    def __len__(self):
        return len(self.frame_ids)

# ==============================================================================
# CLASS: Single Scene Processor
# ==============================================================================
class SceneProcessor:
    def __init__(self, config: ConfigLoader, scene_id: str):
        self.cfg = config
        self.scene_id = scene_id
        self.logger = logging.getLogger("SceneProcessor")
        self.output_dir = Path(self.cfg.paths["output_base_root"]) / scene_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self._init_models()
        
        # Use Universal Dataset
        self.dataset = UniversalDataset(
            root_dir=self.cfg.paths["dataset_root"], 
            sequence=scene_id, 
            config=self.cfg,
            stride=self.cfg.params["stride"],
            end=self.cfg.params["end_frame"]
        )
        self.scene_objects = []

    def _init_models(self):
        model_dir = Path(self.cfg.paths["model_dir"])
        device = self.cfg.params["device"]
        
        self.logger.info("Loading YOLO...")
        self.yolo = YOLO(model_dir / self.cfg.models["yolo_weight"])
        if Path(self.cfg.paths["class_file"]).exists():
            with open(self.cfg.paths["class_file"], 'r') as f:
                classes = [line.strip() for line in f.readlines() if line.strip()]
            self.yolo.set_classes(classes)
            
        self.logger.info("Loading SAM...")
        self.sam = SAM(model_dir / self.cfg.models["sam_weight"])
        
        self.logger.info("Loading CLIP...")
        self.clip_model, _, self.clip_pre = open_clip.create_model_and_transforms(
            self.cfg.models["clip_model_type"], 
            pretrained=str(model_dir / self.cfg.models["clip_weight"]), 
            device=device
        )
        self.clip_model.eval()
        self.vlm_agent = VLMAgent(self.cfg.vlm)

    def _merge_logic(self, target: Dict, source: Dict) -> Dict:
        target["feature"] = 0.8 * target["feature"] + 0.2 * source["feature"]
        target["pcd"] = np.concatenate([target["pcd"], source["pcd"]], axis=0)
        target["pcd_colors"] = np.concatenate([target["pcd_colors"], source["pcd_colors"]], axis=0)
        
        if len(target["pcd"]) > 5000:
            idx = np.arange(len(target["pcd"])); np.random.shuffle(idx); idx = idx[:5000]
            target["pcd"] = target["pcd"][idx]; target["pcd_colors"] = target["pcd_colors"][idx]
            
        target["count"] += 1
        target["orig_frame_ids"].extend(source["orig_frame_ids"])
        target["frame_bboxes"].update(source["frame_bboxes"])
        
        if source["crop_area"] > target["crop_area"]:
            target["best_crop"] = source["best_crop"]
            target["crop_area"] = source["crop_area"]
            target["analysis_source_frame"] = source["analysis_source_frame"]
            target["label_name"] = source["label_name"]
        return target

    def _calculate_similarity(self, obj_a: Dict, obj_b: Dict) -> float:
        ca, cb = np.mean(obj_a["pcd"], axis=0), np.mean(obj_b["pcd"], axis=0)
        dist = np.linalg.norm(ca - cb)
        min_a, max_a = np.min(obj_a["pcd"], axis=0), np.max(obj_a["pcd"], axis=0)
        min_b, max_b = np.min(obj_b["pcd"], axis=0), np.max(obj_b["pcd"], axis=0)
        iou = GeometryUtils.calculate_3d_iou(np.concatenate([min_a, max_a]), np.concatenate([min_b, max_b]))
        fa, fb = obj_a["feature"], obj_b["feature"]
        sim_f = np.dot(fa, fb) / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-6)
        
        if iou > 0.3 and dist < 0.5: return 1.0
        return 0.6 * sim_f + 0.2 * sim_d + 0.2 * iou if (sim_d := max(0, 1 - dist)) else 0

    def save_annotated_images(self, obj: Dict):
        label_safe = obj['label_name'].replace(" ", "_").replace("/", "_")
        obj_dir = self.output_dir / "objects" / f"{obj['combined_index']}_{label_safe}"
        obj_dir.mkdir(parents=True, exist_ok=True)
        frame_ids = sorted(list(set(obj["orig_frame_ids"])))
        dataset_path = Path(self.cfg.paths["dataset_root"]) / self.scene_id
        rgb_s = self.cfg.data_format.get("rgb_suffix", "-rgb.png")
        
        for i in np.linspace(0, len(frame_ids) - 1, min(len(frame_ids), self.cfg.params["max_save_images"]), dtype=int):
            fid = frame_ids[i]
            img_path = dataset_path / f"{fid}{rgb_s}"
            if not img_path.exists(): continue
            try:
                if fid in obj.get("frame_bboxes", {}):
                    image = Image.open(img_path).convert("RGB").resize((self.dataset.width, self.dataset.height))
                    ImageDraw.Draw(image).rectangle(obj["frame_bboxes"][fid], outline="red", width=3)
                    image.save(obj_dir / f"{fid}.jpg", quality=85)
            except: pass

    def run(self):
        self.logger.info(f"Processing scene: {self.scene_id} | Scale: {self.cfg.params['depth_scale']}")
        device = self.cfg.params["device"]
        
        for i in tqdm(range(len(self.dataset)), desc="Frames"):
            color_np, depth_np, intr, pose, fid, color_pil = self.dataset[i]
            depth_t = torch.from_numpy(depth_np.astype(np.float32)).to(device) / self.cfg.params["depth_scale"]
            pose_t = torch.from_numpy(pose).float().to(device)
            
            results = self.yolo(color_pil, verbose=False, conf=self.cfg.params["conf_thresh"])[0]
            if not results.boxes: continue
            
            boxes, classes, names = results.boxes.xyxy.cpu().numpy(), results.boxes.cls.cpu().numpy(), results.names
            sam_res = self.sam(color_np, bboxes=boxes, verbose=False)
            if not sam_res[0].masks: continue
            
            for j, mask_t in enumerate(sam_res[0].masks.data):
                if names[int(classes[j])] in ["wall", "floor", "ceiling"]: continue
                pcd, pcd_colors = GeometryUtils.project_depth_to_points(depth_t, color_np, intr, pose_t, mask_t.bool(), device)
                if len(pcd) < 30: continue
                
                x1, y1, x2, y2 = map(int, boxes[j])
                crop = color_pil.crop((x1, y1, x2, y2))
                with torch.no_grad():
                    feat = self.clip_model.encode_image(self.clip_pre(crop).unsqueeze(0).to(device)).cpu().numpy().flatten()
                
                new_obj = {"label_name": names[int(classes[j])], "feature": feat, "pcd": pcd, "pcd_colors": pcd_colors,
                           "count": 1, "best_crop": crop, "crop_area": (x2-x1)*(y2-y1), "orig_frame_ids": [fid],
                           "analysis_source_frame": fid, "frame_bboxes": {fid: [x1, y1, x2, y2]}}
                
                best_score, best_idx = 0, -1
                for idx, exist in enumerate(self.scene_objects):
                    score = self._calculate_similarity(exist, new_obj)
                    if score > best_score: best_score, best_idx = score, idx
                
                if best_score > self.cfg.params["match_thresh"]: self.scene_objects[best_idx] = self._merge_logic(self.scene_objects[best_idx], new_obj)
                else: self.scene_objects.append(new_obj)
        self._finalize_results()

    def _finalize_results(self):
        self.logger.info("Finalizing results...")
        final_nodes, all_pts, all_cols = [], [], []
        
        for idx, obj in enumerate(tqdm(self.scene_objects, desc="Analyzing Objects")):
            if obj["count"] < 2: continue
            all_pts.append(obj["pcd"]); all_cols.append(obj["pcd_colors"])
            attrs = self.vlm_agent.analyze_attributes(obj["best_crop"], obj["label_name"])
            center, dims = np.mean(obj["pcd"], axis=0), np.max(obj["pcd"], axis=0) - np.min(obj["pcd"], axis=0)
            
            obj["combined_index"] = len(final_nodes)
            self.save_annotated_images(obj)
            final_nodes.append({
                "combined_index": obj["combined_index"], "label_name": f"{attrs['color_analysis']} {obj['label_name']}",
                "center": center.tolist(), "dimensions": dims.tolist(), "orig_frame_ids": sorted(list(set(obj["orig_frame_ids"]))),
                "color_analysis": attrs["color_analysis"], "material": attrs["material"], "scene_id": self.scene_id,
                "left_of": [], "right_of": [], "above": [], "below": []
            })
            
        centers = [np.array(n["center"]) for n in final_nodes]
        for i, A in enumerate(final_nodes):
            for j, B in enumerate(final_nodes):
                if i == j: continue
                diff = centers[i] - centers[j]
                if np.linalg.norm(diff) > 3.0: continue
                if diff[0] < -0.5: A["left_of"].append(B["combined_index"])
                if diff[0] > 0.5: A["right_of"].append(B["combined_index"])
                if diff[1] > 0.3: A["above"].append(B["combined_index"])
                if diff[1] < -0.3: A["below"].append(B["combined_index"])

        with open(self.output_dir / f"scene_graph_{self.scene_id}.json", "w") as f: json.dump(final_nodes, f, indent=2)
        if all_pts: GeometryUtils.save_point_cloud_ply(np.concatenate(all_pts), np.concatenate(all_cols), str(self.output_dir / f"scene_full_{self.scene_id}.ply"))
        self.logger.info(f"Done. Output saved to {self.output_dir}")

# ==============================================================================
# CLASS: Batch Manager
# ==============================================================================
class BatchManager:
    def __init__(self, config: ConfigLoader):
        self.cfg = config
        self.log_dir = Path(self.cfg.paths["output_base_root"])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.logger = LogManager.setup_logger("BatchManager", self.log_dir / "batch_run_summary.log")

    def get_all_scenes(self) -> List[str]:
        root = Path(self.cfg.paths["dataset_root"])
        if not root.exists():
            self.logger.error(f"Dataset root not found: {root}")
            return []
        # Changed: Accept ANY directory as a scene
        scenes = [d.name for d in root.iterdir() if d.is_dir()]
        scenes.sort()
        return scenes

    def run_batch(self):
        scenes = self.get_all_scenes()
        total = len(scenes)
        self.logger.info(f"=== Batch processing {total} scenes ===")
        success, fail = 0, 0
        python_exe = self.cfg.batch.get("python_exe", "python")
        script_path = sys.argv[0]
        
        for i, scene_id in enumerate(scenes):
            self.logger.info(f"[{i+1}/{total}] Checking Scene: {scene_id}")
            if (self.log_dir / scene_id / f"scene_graph_{scene_id}.json").exists():
                self.logger.info(f"Skipping {scene_id} - Already exists.")
                success += 1; continue
                
            cmd = [python_exe, script_path, "--mode", "single", "--scene_id", scene_id, "--config", str(self.cfg.config_path)]
            try:
                subprocess.run(cmd, check=True)
                if (self.log_dir / scene_id / f"scene_graph_{scene_id}.json").exists(): success += 1
                else: fail += 1; self.logger.error(f"Failed: {scene_id}")
            except:
                fail += 1; self.logger.error(f"Crashed: {scene_id}")
                if not self.cfg.batch.get("continue_on_error", True): break
        self.logger.info(f"Batch Complete. Success: {success}, Failed: {fail}")

# ==============================================================================
# MAIN
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["single", "batch"])
    parser.add_argument("--scene_id", type=str)
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    
    try: config = ConfigLoader(args.config)
    except Exception as e: print(f"Config Error: {e}"); return

    if args.mode == "single":
        if not args.scene_id: print("Error: --scene_id required"); return
        LogManager.setup_logger("SingleWorker")
        SceneProcessor(config, args.scene_id).run()
    elif args.mode == "batch":
        BatchManager(config).run_batch()

if __name__ == "__main__":
    main()
