import streamlit as st
import requests
import sys
from pathlib import Path
import networkx as nx
from pyvis.network import Network
import tempfile
import tkinter as tk
from tkinter import filedialog

# Add project root to python path
sys.path.append(str(Path(__file__).parent.parent))

# API Configuration
API_URL = "http://localhost:8000"

st.set_page_config(page_title="Image Webnet", layout="wide")

st.title("🕸️ Image Webnet")
st.markdown("Local Visual Search & Knowledge Graph")

# Sidebar for Indexing
with st.sidebar:
    st.header("Add Images")
    
    # 1. Upload Section (Primary)
    st.subheader("1. Upload Files")
    st.info("Supports JPG, PNG, WEBP, and ZIP.")
    uploaded_files = st.file_uploader("Drag & Drop", accept_multiple_files=True, type=['png', 'jpg', 'jpeg', 'webp', 'zip'])
    
    if uploaded_files and st.button("Process Uploads"):
        with st.spinner(f"Processing {len(uploaded_files)} images..."):
            try:
                # 1. Upload & Index
                files = [('files', (file.name, file, file.type)) for file in uploaded_files]
                res = requests.post(f"{API_URL}/index/upload", files=files)
                
                if res.status_code == 200:
                    count = res.json()['count']
                    # 2. Auto-build Graph (using current threshold)
                    # We default to 0.5 for auto-build to ensure some edges appear
                    requests.post(f"{API_URL}/graph/build", json={"threshold": 0.5})
                    st.success(f"Success! {count} images added & Graph updated.")
                else:
                    st.error(f"Error: {res.text}")
            except Exception as e:
                st.error(f"Failed: {e}")

    st.markdown("---")

    # 2. Folder Scan
    st.subheader("2. Scan Local Folder")
    
    if 'scan_path' not in st.session_state:
        st.session_state.scan_path = "."

    col_path, col_btn = st.columns([3, 1])
    
    with col_btn:
        if st.button("📂 Browse"):
            try:
                root = tk.Tk()
                root.withdraw()
                root.wm_attributes('-topmost', 1)
                selected_path = filedialog.askdirectory(master=root)
                root.destroy()
                if selected_path:
                    st.session_state.scan_path = selected_path
                    st.rerun()
            except Exception as e:
                st.error(f"Picker failed: {e}")
    
    with col_path:
        folder_path = st.text_input("Path", value=st.session_state.scan_path, label_visibility="collapsed")

    if st.button("Index Folder"):
        with st.spinner("Indexing..."):
            try:
                res = requests.post(f"{API_URL}/index/folder", json={"folder_path": folder_path})
                if res.status_code == 200:
                    requests.post(f"{API_URL}/graph/build", json={"threshold": 0.5})
                    st.success(f"Indexed {res.json()['count']} images & Updated Graph!")
                else:
                    st.error(f"Error: {res.text}")
            except Exception as e:
                st.error(f"Connection failed: {e}")

    st.divider()
    st.header("Graph Controls")
    # Default threshold lowered to 0.25 based on observed CLIP scores
    threshold = st.slider("Similarity Threshold", 0.0, 1.0, 0.25, 0.01)
    if st.button("Rebuild Graph"):
        with st.spinner("Building Graph..."):
            try:
                res = requests.post(f"{API_URL}/graph/build", json={"threshold": threshold})
                if res.status_code == 200:
                    data = res.json()
                    st.success(f"Graph Built: {data['nodes']} nodes, {data['edges']} edges")
                else:
                    st.error(f"Error: {res.text}")
            except Exception as e:
                st.error(f"Connection failed: {e}")
    
    st.divider()
    st.header("Database Inspector")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Check Index Stats"):
            try:
                res = requests.get(f"{API_URL}/index/stats")
                if res.status_code == 200:
                    stats = res.json()
                    st.write(f"Total Indexed Images: {stats['count']}")
                    with st.expander("View Indexed Paths"):
                        st.write(stats['paths'])
                else:
                    st.error("Failed to fetch stats")
            except Exception as e:
                st.error(f"Error: {e}")
    with col2:
        if st.button("⚠️ Clear All Data"):
            if st.button("Confirm Clear?"):
                try:
                    requests.post(f"{API_URL}/index/clear")
                    st.success("Index cleared!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")

# Main Tabs
tab1, tab2 = st.tabs(["🔍 Search", "🕸️ Knowledge Graph"])

with tab1:
    col_search, col_filter = st.columns([3, 1])
    with col_search:
        query = st.text_input("Search by text description...", "ironman")
    with col_filter:
        min_score = st.slider("Min Score", 0.0, 1.0, 0.2, 0.01)
    
    if st.button("Search") or query:
        try:
            res = requests.post(f"{API_URL}/search/text", json={"query": query, "limit": 20})
            if res.status_code == 200:
                results = res.json()
                
                # Filter results by score
                filtered_results = [r for r in results if r['score'] >= min_score]
                
                if not filtered_results:
                    st.warning(f"No results found above score {min_score}. Try lowering the threshold.")
                else:
                    st.success(f"Found {len(filtered_results)} matches.")
                
                # Display Grid
                cols = st.columns(4)
                for idx, item in enumerate(filtered_results):
                    with cols[idx % 4]:
                        path = item['path']
                        score = item['score']
                        meta = item['metadata']
                        
                        try:
                            st.image(path, use_container_width=True)
                            st.caption(f"Score: {score:.2f}")
                            with st.expander("Details"):
                                st.text(Path(path).name)
                                if meta and meta.get('ocr_text'):
                                    st.text("OCR: " + meta['ocr_text'][:100] + "...")
                        except Exception as e:
                            st.error(f"Missing file: {path}")
            else:
                st.error("Search failed.")
        except Exception as e:
            st.error(f"API Error: {e}. Is the server running?")

import base64
from io import BytesIO
from PIL import Image

def get_image_base64(path):
    """Convert image to base64 string for PyVis."""
    try:
        img = Image.open(path)
        img.thumbnail((100, 100)) # Resize for performance
        buffered = BytesIO()
        img.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return f"data:image/jpeg;base64,{img_str}"
    except Exception:
        return None

with tab2:
    st.header("Visual Knowledge Graph")
    st.info("Nodes are actual photos. Edges represent visual similarity.")
    
    from core.config import STORAGE_DIR
    import pickle
    
    graph_path = STORAGE_DIR / "image_graph.pkl"
    
    if graph_path.exists():
        try:
            with open(graph_path, "rb") as f:
                G = pickle.load(f)
            
            st.metric("Total Nodes", G.number_of_nodes())
            st.metric("Total Edges", G.number_of_edges())
            
            if G.number_of_nodes() > 0:
                # Create PyVis Network
                net = Network(height="700px", width="100%", bgcolor="#111111", font_color="white")
                
                # Configure Physics for "Web" layout
                net.force_atlas_2based()
                
                # Add Nodes with Images
                progress_bar = st.progress(0)
                total_nodes = G.number_of_nodes()
                
                for i, node in enumerate(G.nodes()):
                    # Update progress every 10 nodes
                    if i % 10 == 0:
                        progress_bar.progress(min(i / total_nodes, 1.0))
                        
                    img_b64 = get_image_base64(node)
                    label = Path(node).name
                    
                    if img_b64:
                        net.add_node(node, label=label, shape='image', image=img_b64, size=30)
                    else:
                        net.add_node(node, label=label, color='red')
                
                progress_bar.empty()
                
                # Add Edges
                for source, target, data in G.edges(data=True):
                    weight = data.get('weight', 0)
                    # Thicker edges for stronger similarity
                    width = weight * 5 
                    net.add_edge(source, target, value=weight, width=width, color='#444444')

                # Save and Display
                with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as tmp:
                    net.save_graph(tmp.name)
                    with open(tmp.name, 'r', encoding='utf-8') as f:
                        html_string = f.read()
                    st.components.v1.html(html_string, height=700)
            else:
                st.warning("Graph is empty. Click 'Rebuild Graph' in sidebar.")
                
        except Exception as e:
            st.error(f"Error loading graph: {e}")
    else:
        st.warning("No graph found. Please index images and build graph.")
