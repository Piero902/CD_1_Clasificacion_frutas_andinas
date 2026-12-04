# Clasificador de Frutas y Cultivos Andinos Peruanos — PC3

Aplicación en Streamlit para inferencia de 6 categorías peruanas: **Lúcuma, Chirimoya, Aguaymanto, Ají amarillo, Rocoto y Maíz morado**.

## Integrantes
- Orellana Nolasco, Piero — 20221409
- Sanchez Villena, Estefany — 20221417
- Peraltilla Parraguez, Angel — 20221413
- Morales Carlos, Mauricio — 20221407

## Estructura de archivos
```text
streamlit_pc3_frutas_andinas/
├── app.py
├── requirements.txt
├── README.md
└── models/
    ├── metadata_pc3.json
    ├── cnn_pc3_frutas_andinas.keras
    └── modelo_pc3_frutas_andinas.joblib   (opcional si winner_type == "cnn")
```

## Cómo ejecutar localmente o en Streamlit Community Cloud
1. Descarga `metadata_pc3.json` y `cnn_pc3_frutas_andinas.keras` desde la última celda de `PC3_Frutas_Andinas_Estilo_Clase (2).ipynb` y colócalos en `models/`.
2. Instala dependencias: `pip install -r requirements.txt`
3. Ejecuta: `streamlit run app.py`
4. Para despliegue público, sube esta carpeta a un repositorio de GitHub y conéctalo en [share.streamlit.io](https://share.streamlit.io) apuntando a `app.py`.
