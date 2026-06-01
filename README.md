# lab-rag-web
RAG webpage system for lab

# file system

```
md
    [20250515_John] experiment.md
pdf
    [20250515_John] experiment.pdf
pptx
    [20250515_John] experiment.pptx
app.py
build_rag_db.py
convert_pptx_to_md.py
convert_pptx_to_pdf.py
```

# quickstart

## create environment
```sh
conda create -n ragweb python==3.11
conda activate ragweb
apt-get install libmagickwand-dev
pip install -r requirements.txt
```

## generate vector database
```sh
python convert_pptx_to_md.py
python convert_pptx_to_pdf.py
python build_rag_db.py --db-path rag_256.db --chunk-tokens 256 --chunk-token-overlap 40 --rebuild
```

## run app
```sh
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```
