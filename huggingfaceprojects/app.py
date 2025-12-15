from flask import Flask, request, jsonify, render_template
# from transformers import pipeline (moved inside load_model)
import traceback
import sys
print("Server starting...", flush=True)

app = Flask(__name__)

# Lazy-loaded model (CRITICAL)
generator = None

def load_model():
    global generator
    if generator is None:
        print("Loading model...", flush=True)
        from transformers import pipeline # Lazy import
        generator = pipeline(
            "text-generation",
            model="gpt2",      # SAFE starter model
            device=-1          # force CPU
        )
        print("Model loaded successfully")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/generate", methods=["POST"])
def generate():
    try:
        load_model()

        data = request.get_json()
        prompt = data.get("prompt", "")

        if not prompt:
            return jsonify({"error": "Empty prompt"}), 400

        result = generator(
            prompt,
            max_length=120,
            do_sample=True,
            temperature=0.8
        )

        return jsonify({
            "generated_text": result[0]["generated_text"]
        })

    except Exception as e:
        print("ERROR DURING GENERATION")
        traceback.print_exc()   # THIS IS WHY YOUR ERROR WAS INVISIBLE
        return jsonify({
            "error": "Model failed to load or generate text"
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
