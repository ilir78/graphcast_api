from fastapi import FastAPI, HTTPException
from schemas.forecast_request import ForecastRequest, ForecastResponse
from models.graphcast_model import graphcast_instance
import time
import logging

# --- CONFIGURATION DES LOGS ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="GraphCast AI API",
    description="API d'inférence pour le modèle de prédiction météo GraphCast",
    version="1.0.0"
)

@app.get("/health")
async def health_check():
    """Vérifie l'état de l'API et charge le modèle au premier appel"""
    try:
        graphcast_instance.load_model()
        return {
            "status": "online",
            "model_ready": graphcast_instance.is_loaded,
            "device": "CPU"
        }
    except Exception as e:
        logger.error(f"Erreur HealthCheck : {str(e)}")
        return {"status": "error", "message": str(e)}

# On retire 'response_model=ForecastResponse' pour laisser passer la structure souple
@app.post("/predict")
async def predict(request: ForecastRequest):
    """Point d'accès pour l'inférence GraphCast"""
    start_time = time.time()
    
    try:
        logger.info(f"📥 Requête reçue : Area={request.area}, Steps={request.prediction_steps}")
        
        # Exécution de l'inférence via ton modèle
        predictions = graphcast_instance.predict(request)
        
        execution_time = time.time() - start_time
        logger.info(f"✅ Inférence terminée en {execution_time:.2f}s")
        
        # Retour structuré compatible avec l'orchestrateur
        return {
            "status": "success",
            "execution_time": round(execution_time, 4),
            "predictions": predictions
        }
        
    except Exception as e:
        # LOG CRUCIAL : Affiche l'erreur exacte dans la console de l'API
        logger.error(f"❌ CRASH INTERNE API : {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, 
            detail=f"Erreur interne lors de l'inférence : {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    # Assure-toi que l'orchestrateur pointe bien sur le port 8001
    uvicorn.run(app, host="127.0.0.1", port=8001)