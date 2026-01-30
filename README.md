# 🧠 GraphCast Model API (Étape 12)

Cette API expose le modèle d'IA GraphCast comme un service web indépendant. Elle permet de découpler le calcul lourd (Inférence) du reste du pipeline d'acquisition de données.

## 🚀 Lancement Rapide

1. **Démarrer le serveur :**
   ```powershell
   python -m uvicorn main:app --reload
Vérifier l'état du modèle : Accéder à http://127.0.0.1:8000/health (Le premier chargement peut prendre 1 à 2 minutes sur CPU).

🛠️ Endpoints
GET /health : Vérifie si le modèle .npz est bien chargé en mémoire vive.

POST /predict : Reçoit les snapshots météo et retourne les prédictions.

GET /docs : Interface Swagger interactive pour tester les requêtes.

🧪 Tests Automatisés
Pour valider la communication entre l'API et le modèle sans envoyer de données manuelles :

PowerShell

python tests/test_api.py
📂 Structure Technique
models/graphcast_model.py : Gère le Singleton du modèle (chargement unique en RAM).

schemas/forecast_request.py : Validation stricte des données via Pydantic.

main.py : Chef d'orchestre utilisant le mode Lifespan pour la stabilité du service.

Note : Pour le moment, l'API retourne des prédictions simulées. La logique d'inférence réelle JAX est implémentée à l'Étape 13.


---

### 🧠 Le mot du co-pilote (Rigueur finale)

L'Étape 12 est maintenant **terminée et documentée**. 



**Ce que nous avons appris ici :**
* Charger un modèle de plusieurs Go sur Windows demande de la patience (Lazy Loading).
* Tester avec `httpx` permet de s'assurer que l'API ne crash pas sous la charge.