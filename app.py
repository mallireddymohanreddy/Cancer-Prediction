from flask import Flask, request, jsonify, redirect
from flask_jwt_extended import JWTManager, jwt_required, create_access_token
import bcrypt
import os
from werkzeug.utils import secure_filename
from new_cat import predict_from_fasta
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Enable CORS for cross-origin requests
app.config['JWT_SECRET_KEY'] = 'e081e0c22d787edf1504c45773c9407f'  # Use a secure key
jwt = JWTManager(app)

# In-memory user storage
users = {}

# Register endpoint
@app.route('/register', methods=['POST'])
def register():
    data = request.get_json()
    username = data.get('username')
    email = data.get('email')
    password = data.get('password')

    if not username or not email or not password:
        return jsonify({'message': 'All fields are required'}), 400

    if email in users:
        return jsonify({'message': 'Email already exists'}), 400

    hashed_password = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
    users[email] = {'username': username, 'password': hashed_password}
    return jsonify({'message': 'Registration successful'}), 201

# Login endpoint
@app.route('/login', methods=['POST'])
def login():
    data = request.get_json()
    email = data.get('email')
    password = data.get('password')

    user = users.get(email)
    if user and bcrypt.checkpw(password.encode('utf-8'), user['password']):
        access_token = create_access_token(identity=email)
        return jsonify({'token': access_token}), 200
    return jsonify({'message': 'Invalid credentials'}), 401

# Predict endpoint
@app.route('/predict', methods=['POST'])
@jwt_required()
def predict():
    if 'nucleotide' not in request.files or 'protein' not in request.files:
        return jsonify({'message': 'Both nucleotide and protein files are required'}), 400

    nucleotide_file = request.files['nucleotide']
    protein_file = request.files['protein']

    if nucleotide_file.filename == '' or protein_file.filename == '':
        return jsonify({'message': 'Empty file uploaded'}), 400

    if not (nucleotide_file.filename.endswith('.fasta') and protein_file.filename.endswith('.fasta')):
        return jsonify({'message': 'Files must be .fasta format'}), 400

    # Save files temporarily
    upload_folder = 'uploads'
    os.makedirs(upload_folder, exist_ok=True)
    nucleotide_path = os.path.join(upload_folder, secure_filename(nucleotide_file.filename))
    protein_path = os.path.join(upload_folder, secure_filename(protein_file.filename))
    nucleotide_file.save(nucleotide_path)
    protein_file.save(protein_path)

    try:
        # Call prediction function
        predictions = predict_from_fasta(nucleotide_path, protein_path)
        # Clean up
        os.remove(nucleotide_path)
        os.remove(protein_path)
        return jsonify({'predictions': predictions}), 200
    except Exception as e:
        # Clean up in case of error
        if os.path.exists(nucleotide_path):
            os.remove(nucleotide_path)
        if os.path.exists(protein_path):
            os.remove(protein_path)
        return jsonify({'message': f'Prediction failed: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True)