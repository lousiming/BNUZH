"""
Universal 3D Scene Graph to Neo4j Importer
==========================================

This script recursively scans a directory for `scene_graph_*.json` files 
and imports the structured scene data into a Neo4j Graph Database.

Features:
- Recursive file scanning
- Idempotent imports (prevents duplicates)
- Configurable via YAML
- Batch processing for performance

Usage:
    python import_to_neo4j.py --config config_neo4j.yaml
"""

import os
import json
import re
import glob
import yaml
import argparse
import time
from pathlib import Path
from neo4j import GraphDatabase
from typing import List, Dict, Any, Optional

class Neo4jImporter:
    """
    Handles connection and data ingestion into Neo4j.
    """
    
    def __init__(self, config_path: str):
        self.cfg = self._load_config(config_path)
        self.uri = self.cfg['neo4j']['uri']
        self.auth = (self.cfg['neo4j']['user'], self.cfg['neo4j']['password'])
        self.driver = GraphDatabase.driver(self.uri, auth=self.auth)
        self.batch_size = self.cfg['options'].get('batch_size', 100)
        
        print(f"🔌 Connected to Neo4j at {self.uri}")

    def _load_config(self, path: str) -> Dict:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    def close(self):
        self.driver.close()
        print("🔌 Connection closed.")

    # ================= Database Operations =================

    def clear_database(self):
        """DANGER: Deletes ALL nodes and relationships."""
        print("⚠️  WARNING: Clearing entire database...")
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        print("✅ Database cleared.")

    def delete_scene(self, scene_id: str):
        """Deletes a specific scene and all its objects."""
        with self.driver.session() as session:
            session.run("MATCH (s:Scene {scene_id: $sid}) DETACH DELETE s", sid=scene_id)
            session.run("MATCH (o {scene_id: $sid}) DETACH DELETE o", sid=scene_id)

    def check_scene_exists(self, scene_id: str) -> bool:
        with self.driver.session() as session:
            res = session.run("MATCH (s:Scene {scene_id: $sid}) RETURN count(s) as c", sid=scene_id)
            return res.single()['c'] > 0

    # ================= Node & Relation Creation =================

    def _clean_label(self, label: str) -> str:
        """Sanitizes labels for Neo4j compatibility."""
        if not label: return "unnamed"
        clean = re.sub(r'[^\w\s]', '_', str(label))
        clean = re.sub(r'\s+', '_', clean).strip('_').lower()
        if clean and clean[0].isdigit(): clean = f"obj_{clean}"
        return clean or "unnamed"

    def _create_scene_node(self, tx, scene_id: str, obj_count: int):
        query = """
        MERGE (s:Scene {scene_id: $sid})
        ON CREATE SET s.object_count = $count, s.created_at = timestamp()
        ON MATCH SET s.updated_at = timestamp()
        """
        tx.run(query, sid=scene_id, count=obj_count)

    def _create_object_nodes(self, tx, scene_id: str, objects: List[Dict]):
        """Batch creates object nodes."""
        query = """
        UNWIND $batch AS obj
        MERGE (o:Object {combined_index: obj.idx, scene_id: $sid})
        SET o += obj.props
        
        // Add dynamic label based on object name
        WITH o, obj
        CALL apoc.create.addLabels(o, [obj.label]) YIELD node
        RETURN count(node)
        """
        # Note: Using APOC for dynamic labels is best, but if APOC isn't installed,
        # we fall back to a fixed label 'Object' and a property 'class'.
        # For standard Neo4j without APOC, we use python loop or a simpler query.
        
        # Simplified approach without APOC dependency for maximum compatibility:
        for obj in objects:
            clean_label = self._clean_label(obj.get("label_name"))
            props = {
                "original_label": obj.get("label_name", "Unknown"),
                "scannet_label": obj.get("scannet_label", "Unknown"),
                "center": obj.get("center", []),
                "dimensions": obj.get("dimensions", []),
                "color": obj.get("color_analysis", "Unknown"),
                "material": obj.get("material", "Unknown"),
                "frame": obj.get("analysis_source_frame")
            }
            # Remove None values
            props = {k: v for k, v in props.items() if v is not None}
            
            q = f"MERGE (o:`{clean_label}` {{combined_index: $idx, scene_id: $sid}}) SET o += $props"
            tx.run(q, idx=obj.get("combined_index"), sid=scene_id, props=props)

    def _create_relations(self, tx, scene_id: str, objects: List[Dict]):
        """Creates Spatial, Material, and Color relationships."""
        
        # 1. Spatial Relations
        spatial_map = {
            "left_of": "LEFT_OF", "right_of": "RIGHT_OF",
            "above": "ABOVE", "below": "BELOW"
        }
        
        for obj in objects:
            idx = obj.get("combined_index")
            
            # Spatial
            for field, rel_type in spatial_map.items():
                targets = obj.get(field, [])
                if targets:
                    q = f"""
                    MATCH (a {{combined_index: $src, scene_id: $sid}}), 
                          (b {{scene_id: $sid}})
                    WHERE b.combined_index IN $targets
                    MERGE (a)-[:{rel_type}]->(b)
                    """
                    tx.run(q, src=idx, sid=scene_id, targets=targets)

            # Material
            mat = obj.get("material")
            if mat and mat != "Unknown":
                q = """
                MATCH (o {combined_index: $idx, scene_id: $sid})
                MERGE (m:Material {name: $mat})
                MERGE (o)-[:MADE_OF]->(m)
                """
                tx.run(q, idx=idx, sid=scene_id, mat=mat)

            # Color
            col = obj.get("color_analysis")
            if col and col != "Unknown":
                q = """
                MATCH (o {combined_index: $idx, scene_id: $sid})
                MERGE (c:Color {name: $col})
                MERGE (o)-[:HAS_COLOR]->(c)
                """
                tx.run(q, idx=idx, sid=scene_id, col=col)

    # ================= Main Process Logic =================

    def import_scene(self, file_path: str) -> bool:
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            if not data: return False
            scene_id = data[0].get("scene_id")
            if not scene_id: return False

            # Check existence
            exists = self.check_scene_exists(scene_id)
            force = self.cfg['options'].get('force_update', False)

            if exists:
                if force:
                    print(f"🔄 Re-importing {scene_id} (Force Update)...")
                    self.delete_scene(scene_id)
                else:
                    print(f"⏩ Skipping {scene_id} (Already exists).")
                    return True

            print(f"🚀 Importing {scene_id} ({len(data)} objects)...")

            # Execute in a single transaction per scene is often safer for consistency,
            # but for large scenes, we might split it. Here we use sessions.
            with self.driver.session() as session:
                session.write_transaction(self._create_scene_node, scene_id, len(data))
                session.write_transaction(self._create_object_nodes, scene_id, data)
                session.write_transaction(self._create_relations, scene_id, data)

            return True

        except Exception as e:
            print(f"❌ Error processing {os.path.basename(file_path)}: {e}")
            return False

    def run_batch(self):
        root = self.cfg['paths']['results_root']
        if not os.path.exists(root):
            print(f"❌ Error: Root path does not exist: {root}")
            return

        # Option: Clear DB
        if self.cfg['options'].get('clear_db_before_start', False):
            self.clear_database()

        # Find files
        pattern = os.path.join(root, "**", "scene_graph_*.json")
        files = glob.glob(pattern, recursive=True)
        files.sort()

        print(f"📂 Found {len(files)} scene files in {root}")
        
        success_count = 0
        for i, fpath in enumerate(files):
            print(f"[{i+1}/{len(files)}] ", end="")
            if self.import_scene(fpath):
                success_count += 1
        
        print("\n" + "="*40)
        print(f"Batch Complete. Imported: {success_count}/{len(files)}")
        print("="*40)

def main():
    parser = argparse.ArgumentParser(description="Neo4j Importer")
    parser.add_argument("--config", default="config_neo4j.yaml", help="Path to config file")
    args = parser.parse_args()

    importer = None
    try:
        importer = Neo4jImporter(args.config)
        importer.run_batch()
    except Exception as e:
        print(f"Fatal Error: {e}")
    finally:
        if importer:
            importer.close()

if __name__ == "__main__":
    main()
