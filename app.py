"""
Topographic Analysis Tool
Geoinfotech - Kaduna Drone Survey Project
"""

import streamlit as st
import numpy as np
import tempfile
import os
import zipfile
import json
from io import StringIO
from collections import deque

st.set_page_config(
    page_title="Terrain Analysis",
    page_icon="⛰️",
    layout="wide"
)

# Initialize session state for results
if 'results' not in st.session_state:
    st.session_state.results = None
if 'dem_info' not in st.session_state:
    st.session_state.dem_info = None

# Gothic dark theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Crimson+Text:wght@400;600;700&family=Source+Code+Pro:wght@400;500&display=swap');
    
    .stApp {
        background: linear-gradient(180deg, #1a1a1a 0%, #0d0d0d 100%);
    }
    
    .block-container {
        padding-top: 2rem;
        max-width: 1200px;
    }
    
    h1, h2, h3 {
        font-family: 'Crimson Text', serif !important;
        color: #c9a959 !important;
        font-weight: 600;
    }
    
    h1 {
        font-size: 2.5rem !important;
        border-bottom: 1px solid #3d3d3d;
        padding-bottom: 0.75rem;
    }
    
    p, span, label, .stMarkdown {
        color: #b8b8b8 !important;
        font-family: 'Crimson Text', serif;
    }
    
    .stButton > button {
        background: linear-gradient(180deg, #2a2a2a 0%, #1a1a1a 100%);
        color: #c9a959;
        border: 1px solid #3d3d3d;
        font-family: 'Crimson Text', serif;
        font-weight: 600;
    }
    
    .stButton > button:hover {
        border-color: #c9a959;
        background: linear-gradient(180deg, #333 0%, #222 100%);
    }
    
    .stDownloadButton > button {
        background: #1e1e1e !important;
        color: #8fbc8f !important;
        border: 1px solid #3d4d3d !important;
        font-family: 'Source Code Pro', monospace !important;
        font-size: 0.85rem !important;
    }
    
    .stDownloadButton > button:hover {
        background: #252525 !important;
        border-color: #8fbc8f !important;
    }
    
    .stProgress > div > div {
        background: linear-gradient(90deg, #5c4d3d, #c9a959);
    }
    
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input,
    .stTextArea > div > div > textarea {
        background: #1e1e1e;
        color: #d0d0d0;
        border: 1px solid #3d3d3d;
    }
    
    div[data-testid="stMetricValue"] {
        font-family: 'Source Code Pro', monospace;
        color: #c9a959;
    }
    
    hr {border-color: #3d3d3d;}
    
    .stSidebar {background: #141414;}
    .stSidebar h2, .stSidebar h3 {color: #a08060 !important; font-size: 1.1rem !important;}
</style>
""", unsafe_allow_html=True)


# ============================================================================
# OPTIMIZED CORE FUNCTIONS
# ============================================================================

@st.cache_data
def load_geotiff(file_bytes):
    """Load GeoTIFF - cached to avoid reloading."""
    import tifffile
    
    with tempfile.NamedTemporaryFile(delete=False, suffix='.tif') as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    
    with tifffile.TiffFile(tmp_path) as tif:
        data = tif.asarray().astype(np.float32)
        
        if len(data.shape) > 2:
            data = data[0] if data.shape[0] < data.shape[-1] else data[:,:,0]
        
        pixel_size = 1.0
        origin_x, origin_y = 0.0, 0.0
        
        try:
            for page in tif.pages:
                for tag in page.tags.values():
                    if tag.name == 'ModelPixelScaleTag':
                        pixel_size = float(tag.value[0])
                    elif tag.name == 'ModelTiepointTag':
                        if len(tag.value) >= 6:
                            origin_x = float(tag.value[3])
                            origin_y = float(tag.value[4])
        except:
            pass
    
    os.unlink(tmp_path)
    
    data[data < -9000] = np.nan
    data[data > 9000] = np.nan
    
    transform = {'pixel_size': pixel_size, 'origin_x': origin_x, 'origin_y': origin_y}
    return data, transform


def pixel_to_coords(row, col, transform):
    x = transform['origin_x'] + col * transform['pixel_size']
    y = transform['origin_y'] - row * transform['pixel_size']
    return x, y


def calculate_slope(dem, pixel_size):
    """Vectorized slope calculation."""
    padded = np.pad(dem, 1, mode='edge')
    a, b, c = padded[:-2, :-2], padded[:-2, 1:-1], padded[:-2, 2:]
    d, f = padded[1:-1, :-2], padded[1:-1, 2:]
    g, h, i = padded[2:, :-2], padded[2:, 1:-1], padded[2:, 2:]
    
    dzdx = ((c + 2*f + i) - (a + 2*d + g)) / (8 * pixel_size)
    dzdy = ((g + 2*h + i) - (a + 2*b + c)) / (8 * pixel_size)
    
    slope = np.degrees(np.arctan(np.sqrt(dzdx**2 + dzdy**2)))
    slope[np.isnan(dem)] = np.nan
    return slope.astype(np.float32)


def calculate_aspect(dem, pixel_size):
    """Vectorized aspect calculation."""
    padded = np.pad(dem, 1, mode='edge')
    a, b, c = padded[:-2, :-2], padded[:-2, 1:-1], padded[:-2, 2:]
    d, f = padded[1:-1, :-2], padded[1:-1, 2:]
    g, h, i = padded[2:, :-2], padded[2:, 1:-1], padded[2:, 2:]
    
    dzdx = ((c + 2*f + i) - (a + 2*d + g)) / (8 * pixel_size)
    dzdy = ((g + 2*h + i) - (a + 2*b + c)) / (8 * pixel_size)
    
    aspect = np.degrees(np.arctan2(dzdy, -dzdx))
    aspect = 90 - aspect
    aspect[aspect < 0] += 360
    aspect[aspect >= 360] -= 360
    aspect[np.isnan(dem)] = np.nan
    return aspect.astype(np.float32)


def calculate_hillshade(dem, pixel_size, azimuth=315, altitude=45):
    """Vectorized hillshade calculation."""
    padded = np.pad(dem, 1, mode='edge')
    a, b, c = padded[:-2, :-2], padded[:-2, 1:-1], padded[:-2, 2:]
    d, f = padded[1:-1, :-2], padded[1:-1, 2:]
    g, h, i = padded[2:, :-2], padded[2:, 1:-1], padded[2:, 2:]
    
    dzdx = ((c + 2*f + i) - (a + 2*d + g)) / (8 * pixel_size)
    dzdy = ((g + 2*h + i) - (a + 2*b + c)) / (8 * pixel_size)
    
    azimuth_rad = np.radians(360 - azimuth + 90)
    altitude_rad = np.radians(altitude)
    
    slope_rad = np.arctan(np.sqrt(dzdx**2 + dzdy**2))
    aspect_rad = np.arctan2(dzdy, -dzdx)
    
    hillshade = (np.cos(altitude_rad) * np.cos(slope_rad) + 
                 np.sin(altitude_rad) * np.sin(slope_rad) * 
                 np.cos(azimuth_rad - aspect_rad))
    
    hillshade = np.clip(hillshade * 255, 0, 255)
    hillshade[np.isnan(dem)] = np.nan
    return hillshade.astype(np.float32)


def calculate_flow_direction(dem):
    """Vectorized D8 flow direction."""
    rows, cols = dem.shape
    flow_dir = np.zeros((rows, cols), dtype=np.uint8)
    
    neighbors = [
        (-1, -1, 32), (-1, 0, 64), (-1, 1, 128),
        (0, -1, 16), (0, 1, 1),
        (1, -1, 8), (1, 0, 4), (1, 1, 2)
    ]
    weights = [1.414, 1.0, 1.414, 1.0, 1.0, 1.414, 1.0, 1.414]
    
    padded = np.pad(dem, 1, mode='edge')
    max_drop = np.zeros((rows, cols), dtype=np.float32)
    
    for idx, (dr, dc, direction) in enumerate(neighbors):
        neighbor = padded[1+dr:rows+1+dr, 1+dc:cols+1+dc]
        drop = (dem - neighbor) / weights[idx]
        steeper = drop > max_drop
        flow_dir[steeper] = direction
        max_drop[steeper] = drop[steeper]
    
    flow_dir[np.isnan(dem)] = 0
    flow_dir[max_drop <= 0] = 0
    return flow_dir


def calculate_flow_accumulation(flow_dir):
    """Optimized flow accumulation with numpy."""
    rows, cols = flow_dir.shape
    flow_acc = np.ones((rows, cols), dtype=np.float32)
    
    d8_to_offset = {
        1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1),
        16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)
    }
    
    # Build inflow count array
    inflow_count = np.zeros((rows, cols), dtype=np.int32)
    
    for direction, (dr, dc) in d8_to_offset.items():
        mask = flow_dir == direction
        r_src, c_src = np.where(mask)
        r_dst = r_src + dr
        c_dst = c_src + dc
        
        valid = (r_dst >= 0) & (r_dst < rows) & (c_dst >= 0) & (c_dst < cols)
        r_dst, c_dst = r_dst[valid], c_dst[valid]
        
        np.add.at(inflow_count, (r_dst, c_dst), 1)
    
    # Process in topological order
    queue = deque()
    processed = np.zeros((rows, cols), dtype=bool)
    
    # Start with cells that have no inflow
    start_cells = np.where((inflow_count == 0) & (flow_dir != 0))
    for r, c in zip(start_cells[0], start_cells[1]):
        queue.append((r, c))
    
    while queue:
        r, c = queue.popleft()
        if processed[r, c]:
            continue
        processed[r, c] = True
        
        direction = flow_dir[r, c]
        if direction in d8_to_offset:
            dr, dc = d8_to_offset[direction]
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                flow_acc[nr, nc] += flow_acc[r, c]
                inflow_count[nr, nc] -= 1
                if inflow_count[nr, nc] == 0:
                    queue.append((nr, nc))
    
    return flow_acc


def extract_streams(flow_acc, threshold):
    """Extract streams as binary mask."""
    streams = (flow_acc >= threshold).astype(np.uint8)
    return streams


def delineate_watersheds(flow_dir, pore_values):
    """Delineate watersheds from pore values."""
    rows, cols = flow_dir.shape
    watersheds = np.zeros((rows, cols), dtype=np.int32)
    
    d8_to_offset = {
        1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1),
        16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)
    }
    
    # Build reverse flow graph (who flows into each cell)
    inflow_from = {}
    for r in range(rows):
        for c in range(cols):
            inflow_from[(r, c)] = []
    
    for r in range(rows):
        for c in range(cols):
            direction = flow_dir[r, c]
            if direction in d8_to_offset:
                dr, dc = d8_to_offset[direction]
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    inflow_from[(nr, nc)].append((r, c))
    
    # Trace upstream from each pore value
    for ws_id, (pr, pc) in enumerate(pore_values, start=1):
        pr, pc = int(pr), int(pc)
        if not (0 <= pr < rows and 0 <= pc < cols):
            continue
        
        queue = deque([(pr, pc)])
        while queue:
            r, c = queue.popleft()
            if watersheds[r, c] != 0:
                continue
            watersheds[r, c] = ws_id
            
            for ir, ic in inflow_from.get((r, c), []):
                if watersheds[ir, ic] == 0:
                    queue.append((ir, ic))
    
    return watersheds


def generate_contours_fast(dem, transform, interval, max_contours=500):
    """
    Fast contour generation using marching squares approach.
    Only generates a limited number of contours for performance.
    """
    min_elev = np.nanmin(dem)
    max_elev = np.nanmax(dem)
    
    # Calculate levels
    start = np.ceil(min_elev / interval) * interval
    end = np.floor(max_elev / interval) * interval
    levels = np.arange(start, end + interval, interval)
    
    if len(levels) == 0:
        return {"type": "FeatureCollection", "features": []}
    
    # Limit number of levels for very large DEMs
    if len(levels) > 100:
        step = len(levels) // 100
        levels = levels[::step]
    
    features = []
    dem_filled = np.nan_to_num(dem, nan=min_elev - 1000)
    rows, cols = dem.shape
    
    for level in levels:
        if len(features) >= max_contours:
            break
        
        # Binary mask of cells above this level
        above = dem_filled >= level
        
        # Find edges (where above changes)
        edges_h = above[:, 1:] != above[:, :-1]
        edges_v = above[1:, :] != above[:-1, :]
        
        # Get edge coordinates
        h_rows, h_cols = np.where(edges_h)
        v_rows, v_cols = np.where(edges_v)
        
        if len(h_rows) == 0 and len(v_rows) == 0:
            continue
        
        # Sample points along edges (simplified contour)
        all_points = []
        
        # Horizontal edges
        for r, c in zip(h_rows, h_cols):
            x, y = pixel_to_coords(r, c + 0.5, transform)
            all_points.append((x, y, r * cols + c))
        
        # Vertical edges
        for r, c in zip(v_rows, v_cols):
            x, y = pixel_to_coords(r + 0.5, c, transform)
            all_points.append((x, y, r * cols + c))
        
        if len(all_points) < 2:
            continue
        
        # Sort points to create connected lines (simple approach)
        all_points.sort(key=lambda p: p[2])
        
        # Sample to reduce point count
        sample_step = max(1, len(all_points) // 200)
        sampled = all_points[::sample_step]
        
        if len(sampled) >= 2:
            coords = [[p[0], p[1]] for p in sampled]
            features.append({
                "type": "Feature",
                "properties": {"elevation": float(level)},
                "geometry": {"type": "LineString", "coordinates": coords}
            })
    
    return {"type": "FeatureCollection", "features": features}


def streams_to_geojson(streams, flow_acc, transform):
    """Convert stream raster to GeoJSON."""
    from scipy import ndimage
    
    labeled, num_features = ndimage.label(streams)
    features = []
    
    for seg_id in range(1, min(num_features + 1, 200)):
        segment = labeled == seg_id
        rs, cs = np.where(segment)
        
        if len(rs) < 3:
            continue
        
        # Sort by accumulation
        acc_values = flow_acc[segment]
        sort_idx = np.argsort(acc_values)
        
        # Sample points
        step = max(1, len(sort_idx) // 100)
        coords = []
        for idx in sort_idx[::step]:
            r, c = rs[idx], cs[idx]
            gx, gy = pixel_to_coords(r, c, transform)
            coords.append([float(gx), float(gy)])
        
        if len(coords) >= 2:
            features.append({
                "type": "Feature",
                "properties": {"segment_id": int(seg_id), "cells": len(rs)},
                "geometry": {"type": "LineString", "coordinates": coords}
            })
    
    return {"type": "FeatureCollection", "features": features}


def array_to_csv(arr):
    """Convert array to CSV string."""
    output = StringIO()
    np.savetxt(output, arr, delimiter=',', fmt='%.4f')
    return output.getvalue()


def parse_pore_values(content):
    """Parse pore values from text content."""
    pore_values = []
    for line in content.strip().split('\n'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.replace(';', ',').split(',')
        if len(parts) >= 2:
            try:
                r, c = float(parts[0]), float(parts[1])
                pore_values.append((r, c))
            except:
                pass
    return pore_values


def parse_hillshade_params(content):
    """Parse hillshade params from text content."""
    azimuth, altitude = 315, 45
    for line in content.strip().split('\n'):
        line = line.strip().lower()
        if 'azimuth' in line:
            parts = line.split('=') if '=' in line else line.split(':')
            if len(parts) >= 2:
                try:
                    azimuth = float(parts[1].strip())
                except:
                    pass
        elif any(x in line for x in ['altitude', 'height', 'angle']):
            parts = line.split('=') if '=' in line else line.split(':')
            if len(parts) >= 2:
                try:
                    altitude = float(parts[1].strip())
                except:
                    pass
    return azimuth, altitude


# ============================================================================
# MAIN APP
# ============================================================================

def main():
    st.title("⛰️ Terrain Analysis")
    st.caption("Topographic processing for drone survey elevation data")
    
    # Sidebar
    with st.sidebar:
        st.header("Parameters")
        
        st.subheader("Contours")
        contour_interval = st.number_input(
            "Interval (meters)", 
            min_value=0.5, max_value=50.0, value=2.0, step=0.5
        )
        
        st.markdown("---")
        
        st.subheader("Hillshade")
        enable_hillshade = st.checkbox("Generate hillshade")
        
        hillshade_azimuth, hillshade_altitude = 315, 45
        
        if enable_hillshade:
            st.caption("Upload parameters OR use defaults (315°, 45°)")
            hillshade_file = st.file_uploader(
                "Parameters file (optional)",
                type=['txt', 'csv'],
                key="hs_file"
            )
            
            if hillshade_file:
                content = hillshade_file.getvalue().decode('utf-8')
                hillshade_azimuth, hillshade_altitude = parse_hillshade_params(content)
                st.success(f"azimuth={hillshade_azimuth}, altitude={hillshade_altitude}")
            else:
                hillshade_azimuth = st.number_input("Azimuth (0-360)", 0, 360, 315)
                hillshade_altitude = st.number_input("Altitude (1-90)", 1, 90, 45)
        
        st.markdown("---")
        
        st.subheader("Streams")
        stream_threshold = st.number_input(
            "Min accumulation", min_value=10, max_value=50000, value=100, step=10
        )
        
        st.markdown("---")
        
        st.subheader("Watersheds")
        enable_watersheds = st.checkbox("Delineate watersheds")
        
        pore_values = []
        if enable_watersheds:
            st.caption("Upload pore values (row,col per line)")
            pore_file = st.file_uploader("Pore values file", type=['txt', 'csv'], key="pore_file")
            
            if pore_file:
                content = pore_file.getvalue().decode('utf-8')
                pore_values = parse_pore_values(content)
                if pore_values:
                    st.success(f"Loaded {len(pore_values)} pore values")
            else:
                pore_text = st.text_area("Or enter manually:", placeholder="100,150\n200,300", height=80)
                if pore_text:
                    pore_values = parse_pore_values(pore_text)
        
        st.markdown("---")
        st.caption("Geoinfotech • Kaduna Survey")
    
    # Main content
    uploaded_dem = st.file_uploader("Upload DEM (GeoTIFF)", type=['tif', 'tiff'])
    
    if uploaded_dem:
        file_mb = len(uploaded_dem.getvalue()) / (1024 * 1024)
        st.success(f"**{uploaded_dem.name}** ({file_mb:.1f} MB)")
        
        # Process button
        process_clicked = st.button("⚡ Process DEM", type="primary", use_container_width=True)
        
        if process_clicked:
            # Clear previous results
            st.session_state.results = {}
            
            progress = st.progress(0, "Loading DEM...")
            
            # Load DEM (cached)
            dem, transform = load_geotiff(uploaded_dem.getvalue())
            pixel_size = transform['pixel_size']
            
            st.session_state.dem_info = {
                'rows': dem.shape[0],
                'cols': dem.shape[1],
                'min_elev': float(np.nanmin(dem)),
                'max_elev': float(np.nanmax(dem))
            }
            
            # Slope
            progress.progress(10, "Computing slope...")
            slope = calculate_slope(dem, pixel_size)
            st.session_state.results['slope'] = array_to_csv(slope)
            
            # Aspect
            progress.progress(20, "Computing aspect...")
            aspect = calculate_aspect(dem, pixel_size)
            st.session_state.results['aspect'] = array_to_csv(aspect)
            
            # Hillshade
            if enable_hillshade:
                progress.progress(30, "Computing hillshade...")
                hillshade = calculate_hillshade(dem, pixel_size, hillshade_azimuth, hillshade_altitude)
                st.session_state.results['hillshade'] = array_to_csv(hillshade)
                st.session_state.results['hillshade_params'] = f"{hillshade_azimuth},{hillshade_altitude}"
            
            # Flow direction
            progress.progress(40, "Computing flow direction...")
            flow_dir = calculate_flow_direction(dem)
            st.session_state.results['flow_direction'] = array_to_csv(flow_dir.astype(np.float32))
            
            # Flow accumulation
            progress.progress(55, "Computing flow accumulation...")
            flow_acc = calculate_flow_accumulation(flow_dir)
            st.session_state.results['flow_accumulation'] = array_to_csv(flow_acc)
            st.session_state.results['acc_range'] = f"{np.nanmin(flow_acc):.0f},{np.nanmax(flow_acc):.0f}"
            
            # Streams
            progress.progress(70, "Extracting streams...")
            streams = extract_streams(flow_acc, stream_threshold)
            st.session_state.results['streams_csv'] = array_to_csv(streams.astype(np.float32))
            
            streams_geojson = streams_to_geojson(streams, flow_acc, transform)
            st.session_state.results['streams_geojson'] = json.dumps(streams_geojson, indent=2)
            st.session_state.results['stream_info'] = f"{int(np.sum(streams))},{len(streams_geojson['features'])}"
            
            # Watersheds
            if enable_watersheds and pore_values:
                progress.progress(80, "Delineating watersheds...")
                watersheds = delineate_watersheds(flow_dir, pore_values)
                st.session_state.results['watersheds'] = array_to_csv(watersheds.astype(np.float32))
                st.session_state.results['watershed_info'] = f"{len(set(watersheds.flatten())) - 1},{len(pore_values)}"
            
            # Contours
            progress.progress(90, "Generating contours...")
            contours = generate_contours_fast(dem, transform, contour_interval)
            st.session_state.results['contours'] = json.dumps(contours, indent=2)
            st.session_state.results['contour_count'] = len(contours['features'])
            
            progress.progress(100, "Complete!")
            st.session_state.results['stream_threshold'] = stream_threshold
        
        # Display results if available
        if st.session_state.results:
            results = st.session_state.results
            info = st.session_state.dem_info
            
            st.markdown("---")
            
            # Metrics
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rows", f"{info['rows']:,}")
            c2.metric("Cols", f"{info['cols']:,}")
            c3.metric("Min elev", f"{info['min_elev']:.1f}m")
            c4.metric("Max elev", f"{info['max_elev']:.1f}m")
            
            st.markdown("---")
            st.subheader("Downloads")
            
            # Slope
            col1, col2 = st.columns([4, 1])
            col1.markdown("**Slope** — terrain steepness (degrees)")
            col2.download_button("📥 slope.csv", results['slope'], "slope.csv", "text/csv", key="dl_slope")
            
            # Aspect
            col1, col2 = st.columns([4, 1])
            col1.markdown("**Aspect** — slope direction (0-360°)")
            col2.download_button("📥 aspect.csv", results['aspect'], "aspect.csv", "text/csv", key="dl_aspect")
            
            # Hillshade
            if 'hillshade' in results:
                params = results['hillshade_params'].split(',')
                col1, col2 = st.columns([4, 1])
                col1.markdown(f"**Hillshade** — azimuth: {params[0]}°, altitude: {params[1]}°")
                col2.download_button("📥 hillshade.csv", results['hillshade'], "hillshade.csv", "text/csv", key="dl_hs")
            
            # Flow direction
            col1, col2 = st.columns([4, 1])
            col1.markdown("**Flow Direction** — D8 encoding")
            col2.download_button("📥 flow_direction.csv", results['flow_direction'], "flow_direction.csv", "text/csv", key="dl_fd")
            
            # Flow accumulation
            acc_range = results['acc_range'].split(',')
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"**Flow Accumulation** — range: {acc_range[0]} to {acc_range[1]}")
            col2.download_button("📥 flow_accumulation.csv", results['flow_accumulation'], "flow_accumulation.csv", "text/csv", key="dl_fa")
            
            st.info(f"💡 Use threshold between {acc_range[0]} and {acc_range[1]} to extract streams")
            
            # Streams
            stream_info = results['stream_info'].split(',')
            col1, col2, col3 = st.columns([3, 1, 1])
            col1.markdown(f"**Streams** — {stream_info[0]} cells, {stream_info[1]} segments")
            col2.download_button("📥 streams.csv", results['streams_csv'], "streams.csv", "text/csv", key="dl_str_csv")
            col3.download_button("📥 streams.geojson", results['streams_geojson'], "streams.geojson", "application/json", key="dl_str_geo")
            
            # Watersheds
            if 'watersheds' in results:
                ws_info = results['watershed_info'].split(',')
                col1, col2 = st.columns([4, 1])
                col1.markdown(f"**Watersheds** — {ws_info[0]} basins from {ws_info[1]} pore values")
                col2.download_button("📥 watersheds.csv", results['watersheds'], "watersheds.csv", "text/csv", key="dl_ws")
            
            # Contours
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"**Contours** — {results['contour_count']} lines")
            col2.download_button("📥 contours.geojson", results['contours'], "contours.geojson", "application/json", key="dl_cnt")
            
            # ZIP download
            st.markdown("---")
            st.subheader("Download All")
            
            # Build ZIP
            from io import BytesIO
            zip_buffer = BytesIO()
            with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("slope.csv", results['slope'])
                zf.writestr("aspect.csv", results['aspect'])
                zf.writestr("flow_direction.csv", results['flow_direction'])
                zf.writestr("flow_accumulation.csv", results['flow_accumulation'])
                zf.writestr("streams.csv", results['streams_csv'])
                zf.writestr("streams.geojson", results['streams_geojson'])
                zf.writestr("contours.geojson", results['contours'])
                if 'hillshade' in results:
                    zf.writestr("hillshade.csv", results['hillshade'])
                if 'watersheds' in results:
                    zf.writestr("watersheds.csv", results['watersheds'])
            
            zip_buffer.seek(0)
            
            st.download_button(
                "📦 Download All (ZIP)",
                zip_buffer.getvalue(),
                "terrain_analysis.zip",
                "application/zip",
                type="primary",
                use_container_width=True,
                key="dl_zip"
            )
    
    else:
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            ### Terrain
            - **Slope** — steepness (degrees)
            - **Aspect** — direction (0-360°)
            - **Hillshade** — shaded relief
            - **Contours** — elevation lines
            """)
        with col2:
            st.markdown("""
            ### Hydrology
            - **Flow direction** — D8 routing
            - **Flow accumulation** — upstream area
            - **Streams** — drainage network
            - **Watersheds** — catchment basins
            """)


if __name__ == "__main__":
    main()
