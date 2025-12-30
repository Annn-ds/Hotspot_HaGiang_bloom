# === AUTO RUN COMPLETE PIPELINE ===
# Automated execution script with credentials
import os
import sys

# Set NASA Earthdata credentials
os.environ['EARTHDATA_USERNAME'] = 'thienan1010'
os.environ['EARTHDATA_PASSWORD'] = 'Binthienan10102006@@'

# Set GEE Project ID
os.environ['EE_PROJECT_ID'] = 'genial-upgrade-467713-n9'

print("=" * 80)
print("🚀 STARTING AUTOMATED COMPLETE PIPELINE")
print("=" * 80)
print(f"NASA Earthdata User: {os.environ['EARTHDATA_USERNAME']}")
print(f"GEE Project: {os.environ['EE_PROJECT_ID']}")
print("=" * 80)

# Execute complete pipeline
sys.path.append(os.path.dirname(__file__))

from scripts.run_complete_pipeline import CompletePipeline

# Run pipeline
pipeline = CompletePipeline(config_path='configs/pipeline_config.yaml')

# Execute all steps
success = pipeline.run_complete_pipeline(start_step=1, end_step=7)

if success:
    print("\n" + "=" * 80)
    print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("\n📦 Final Outputs:")
    print("   1. models/pretrained/model.pt")
    print("   2. outputs/geojson/hotspots.geojson")
    print("\n🎉 You can now visualize hotspots.geojson in QGIS or geojson.io")
else:
    print("\n❌ Pipeline failed. Check logs above for errors.")
    sys.exit(1)
