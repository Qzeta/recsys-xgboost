# api.py
from flask import Flask, request, jsonify
import logging
from predict import predict

app = Flask(__name__)

@app.route('/recommend', methods=['GET'])
def recommend():
    user_id = request.args.get('user_id', type=int)
    top_n = request.args.get('top_n', default=10, type=int)
    if not user_id:
        return jsonify({'error': 'Missing user_id'}), 400
    try:
        recs = predict(user_id, top_n)
        return jsonify({'user_id': user_id, 'recommendations': recs})
    except Exception as e:
        logging.exception("Prediction failed")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)