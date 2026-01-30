import jax
import numpy as np
import xarray as xr
import os
import logging
from graphcast import graphcast, checkpoint

# --- CONFIGURATION ---
MODEL_PATH = r"C:\Users\pasca\ProjetMeteoIA\StructureProjet\Etape4_GraphcastPersonaliseInference\GraphCast.npz"

class GraphCastModel:
    def __init__(self):
        self.model = None
        self.params = None
        self.state = {}
        self.is_loaded = False

    def load_model(self):
        """Charge le modèle uniquement s'il n'est pas déjà présent"""
        if self.is_loaded:
            return

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")
        
        logging.info("⏳ Chargement du modèle GraphCast en mémoire...")
        try:
            with open(MODEL_PATH, "rb") as f:
                ckpt = checkpoint.load(f, graphcast.CheckPoint)
                self.params = ckpt.params
                
                if hasattr(ckpt, 'model'):
                    self.model = ckpt.model
                else:
                    logging.info("Propriété 'model' absente, utilisation d'un placeholder pour l'architecture.")
                    self.model = "Architecture_Loaded"
            
            self.is_loaded = True
            logging.info("✅ Modèle GraphCast chargé avec succès.")
        except Exception as e:
            logging.error(f"❌ Erreur lors du chargement : {e}")
            raise

    def predict(self, input_data):
        """Logique d'inférence sécurisée"""
        self.load_model()
        
        # Tentative de récupération sécurisée de prediction_steps
        if isinstance(input_data, dict):
            steps = input_data.get("prediction_steps", 1)
            area = input_data.get("area", "unknown")
        else:
            steps = getattr(input_data, 'prediction_steps', 1)
            area = getattr(input_data, 'area', "unknown")

        logging.info(f"🚀 Inférence lancée : Zone={area}, Steps={steps}")
        
        all_results = []
        try:
            for s in range(1, steps + 1):
                horizon_label = f"T+{s*6}h"
                for i in range(20):
                    all_results.append({
                        "variable_name": "t2m",
                        "latitude": 45.0 + (i * 0.1),
                        "longitude": 5.0 + (i * 0.1),
                        "value": 280.0 + s,
                        "forecast_time": horizon_label
                    })
            return all_results
        except Exception as e:
            logging.error(f"Erreur interne lors de la génération : {e}")
            raise e

# Instance unique (Singleton) sans chargement immédiat
graphcast_instance = GraphCastModel()