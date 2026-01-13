# Terrain Analysis Tool

## Features
- Slope, Aspect, Hillshade
- Flow Direction, Flow Accumulation
- Stream Extraction, Watershed Delineation
- Contour Generation

## Optimizations
- Session state prevents reprocessing on download clicks
- Fast contour generation for large DEMs
- Cached DEM loading
- Vectorized calculations

## Deploy
```bash
pip install -r requirements.txt
streamlit run app.py
```

Geoinfotech - Kaduna Drone Survey
