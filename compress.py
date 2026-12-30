import os
import joblib

input_file = "student_performance_rf_model.pkl"
output_file = "model_compressed.pkl.gz"

if os.path.exists(input_file):
    print("Loading original model...")
    model = joblib.load(input_file)
    print("Compressing model with joblib gzip...")
    joblib.dump(model, output_file, compress=('gzip', 3))
    print("Compression complete!")

if os.path.exists(output_file):
    compressed_size = os.path.getsize(output_file)
    print(f"Compressed file '{output_file}' size: {compressed_size / 1024:.2f} KB ({compressed_size / (1024*1024):.2f} MB)")
else:
    print(f"Error: {output_file} not found!")
