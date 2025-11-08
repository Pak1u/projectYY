# backend_app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import traceback

from dotenv import load_dotenv
load_dotenv()
from pdf_utils import save_contract_as_pdf
from legal_utils import (
    read_contract_pdf,
    analyze_contract_pdf_file,
    highlight_non_standard_paragraphs,
    summarize_contract_sections,
    cluster_clauses,
    search_contract,
    llm,
    query_pdf_with_faiss,
    generate_contract
)
from rag_utils import build_faiss_for_pdf, query_pdf_faiss
from legal_utils import llm


app = Flask(__name__)
CORS(app)

# ---------------- CONFIG ----------------
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
ALLOWED_EXTENSIONS = {'pdf'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ---------------- HEALTH ----------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "Backend running successfully."})

#Generates contract in pdf form
@app.route("/generate-contract-pdf", methods=["POST"])
def generate_contract_pdf():
    try:
        data = request.get_json(force=True, silent=True) or {}
        contract_type = data.get("contract_type", "Consulting Agreement")
        parties = data.get("parties", {})
        terms = data.get("terms", {})

        if not parties or not terms:
            return jsonify({"error": "Missing 'parties' or 'terms'"}), 400

        # Generate contract text
        contract_text = generate_contract(contract_type, parties, terms, llm)

        # Save as PDF
        pdf_path = f"outputs/{parties.get('party_a','party')}_contract.pdf"
        save_contract_as_pdf(contract_text, pdf_path)

        return jsonify({"contract_text": contract_text, "pdf_path": pdf_path})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ---------------- HIGHLIGHT NON-STANDARD ----------------
@app.route("/highlight", methods=["POST"])
def highlight():
    try:
        data = request.get_json(force=True, silent=True) or {}
        file_path = data.get("file_path")
        if not file_path or not os.path.exists(file_path):
            return jsonify({"error": f"File not found: {file_path}"}), 404

        # Read full contract text
        contract_text = read_contract_pdf(file_path)

        # Call the fixed helper with reason included
        result = highlight_non_standard_paragraphs(contract_text)

        # Return everything: paragraph, classification, reason, confidence, top clauses
        return jsonify({"paragraph_analysis": result})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ---------------- SUMMARIZE CONTRACT ----------------
@app.route("/summarize", methods=["POST"])
def summarize():
    try:
        data = request.get_json(force=True, silent=True) or {}
        file_path = data.get("file_path")
        if not file_path or not os.path.exists(file_path):
            return jsonify({"error": f"File not found: {file_path}"}), 404

        contract_text = read_contract_pdf(file_path)
        summaries = summarize_contract_sections(contract_text)
        return jsonify({"summaries": summaries})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ---------------- CLUSTER CLAUSES ----------------
@app.route("/cluster", methods=["GET"])
def cluster():
    try:
        n_clusters = int(request.args.get("n_clusters", 10))
        clusters = cluster_clauses(n_clusters)
        # return only top 3 clauses per cluster for brevity
        simplified_clusters = {k: v[:3] for k, v in clusters.items()}
        return jsonify({"clusters": simplified_clusters})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ---------------- SEMANTIC SEARCH ----------------
@app.route("/search", methods=["POST"])
def search():
    try:
        data = request.get_json(force=True, silent=True) or {}
        query = data.get("query", "")
        if not query:
            return jsonify({"error": "Missing 'query' field"}), 400

        result = search_contract(query)
        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ---------------- ANALYZE CONTRACT (FULL PDF) ----------------
@app.route("/analyze-contract", methods=["POST"])
def analyze_contract():
    try:
        # Check for file upload
        if 'file' in request.files:
            file = request.files['file']
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(UPLOAD_FOLDER, filename)
                file.save(filepath)
            else:
                return jsonify({"error": "Invalid file. Only PDF allowed."}), 400
        else:
            data = request.get_json(force=True, silent=True) or {}
            filepath = data.get("file_path")
            if not filepath or not os.path.exists(filepath):
                return jsonify({"error": f"File not found: {filepath}"}), 404

        result = analyze_contract_pdf_file(filepath)

        # Cleanup uploaded file
        if filepath.startswith(UPLOAD_FOLDER):
            os.remove(filepath)

        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ---------------- QUERY PDF (FAISS + LLM) ----------------
@app.route("/query-pdf", methods=["POST"])
def query_pdf():
    try:
        top_k = int(request.form.get("top_k", 5))

        # File upload via form-data
        if 'file' in request.files:
            file = request.files['file']
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(UPLOAD_FOLDER, filename)
                file.save(filepath)
            else:
                return jsonify({"error": "Invalid file. Only PDF allowed."}), 400
        else:
            data = request.get_json(force=True, silent=True) or {}
            filepath = data.get("file_path", "")
            if not filepath or not os.path.exists(filepath):
                return jsonify({"error": f"File not found: {filepath}"}), 404

        data = request.form if 'file' in request.files else request.get_json(force=True, silent=True)
        query_text = data.get("query", "")
        if not query_text:
            return jsonify({"error": "Missing 'query'"}), 400

        # Call helper from legal_utils.py
        result = query_pdf_with_faiss(filepath, query_text, top_k, llm=llm)

        # Cleanup uploaded file
        if filepath.startswith(UPLOAD_FOLDER):
            os.remove(filepath)

        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ---------------- BUILD NEW EMBEDDINGS ----------------
@app.route("/build-pdf-index", methods=["POST"])
def build_pdf_index():
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        file = request.files['file']
        if not file.filename.lower().endswith('.pdf'):
            return jsonify({"error": "Only PDF allowed"}), 400
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        index_name = build_faiss_for_pdf(filepath)
        return jsonify({"message": f"Index built for {filename}", "index_name": index_name})
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ---------------- QUERY NEW EMBEDDINGS ----------------
@app.route("/query-new-pdf", methods=["POST"])
def query_new_pdf():
    try:
        top_k = int(request.form.get("top_k", 5))
        if 'file' in request.files:
            file = request.files['file']
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
        else:
            data = request.get_json(force=True, silent=True) or {}
            filepath = data.get("file_path")

        if not os.path.exists(filepath):
            return jsonify({"error": f"File not found: {filepath}"}), 404

        query = request.form.get("query") or (data.get("query") if data else "")
        if not query:
            return jsonify({"error": "Missing query"}), 400

        faiss_result = query_pdf_faiss(filepath, query, top_k)

        # Combine top chunks and send to Groq LLM
        context = "\n\n".join([r["chunk"] for r in faiss_result["results"]])
        prompt = f"""
        You are a legal document analyst.
        Based on the following context extracted from a contract, answer the question clearly.

        Context:
        {context}

        Question: {query}

        Answer:
        """
        answer = llm.invoke(prompt).content

        return jsonify({
            "query": query,
            "answer": answer,
            "top_chunks": faiss_result["results"]
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/upload-query-pdf", methods=["POST"])
def upload_query_pdf():
    try:
        top_k = int(request.form.get("top_k", 5))
        query_text = request.form.get("query", "")
        if not query_text:
            return jsonify({"error": "Missing query"}), 400

        # File upload
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]
        filename = secure_filename(file.filename)
        if not filename.lower().endswith(".pdf"):
            return jsonify({"error": "Invalid file. Only PDF allowed."}), 400

        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        # --- Combined upload+index+query ---
        from legal_utils import upload_and_query_pdf
        result = upload_and_query_pdf(filepath, query_text, top_k, llm=llm)

        # Optional cleanup (comment out if you want to persist indexes)
        # os.remove(filepath)

        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
