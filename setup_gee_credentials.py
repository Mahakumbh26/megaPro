"""
Helper script to set up Google Earth Engine credentials for Railway.
This script helps convert service account JSON to base64 for Railway.
"""

import os
import json
import base64
import sys

def convert_json_to_base64(json_path):
    """Convert service account JSON file to base64 string."""
    try:
        with open(json_path, 'r') as f:
            json_content = f.read()
        
        # Validate JSON
        json.loads(json_content)
        
        # Convert to base64
        base64_encoded = base64.b64encode(json_content.encode('utf-8')).decode('utf-8')
        
        print("=" * 70)
        print("Google Earth Engine Credentials Converter")
        print("=" * 70)
        print(f"\n✅ Successfully converted: {json_path}")
        print("\n📋 Base64 Encoded String:")
        print("-" * 70)
        print(base64_encoded)
        print("-" * 70)
        print("\n📝 Instructions:")
        print("1. Copy the base64 string above")
        print("2. Go to Railway → Your API Service → Variables")
        print("3. Add new variable:")
        print("   Name: GOOGLE_APPLICATION_CREDENTIALS_JSON")
        print("   Value: (paste the base64 string)")
        print("4. Click 'Add'")
        print("\n⚠️  Keep this string secure! Don't share it publicly.")
        print("=" * 70)
        
        return base64_encoded
        
    except FileNotFoundError:
        print(f"❌ Error: File not found: {json_path}")
        return None
    except json.JSONDecodeError:
        print(f"❌ Error: Invalid JSON file: {json_path}")
        return None
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def verify_service_account(json_path):
    """Verify service account JSON has required fields."""
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        required_fields = ['type', 'project_id', 'private_key_id', 'private_key', 'client_email']
        missing = [field for field in required_fields if field not in data]
        
        if missing:
            print(f"⚠️  Warning: Missing fields: {', '.join(missing)}")
            return False
        
        print(f"✅ Service account verified:")
        print(f"   Project: {data.get('project_id')}")
        print(f"   Email: {data.get('client_email')}")
        return True
        
    except Exception as e:
        print(f"❌ Error verifying service account: {e}")
        return False

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python setup_gee_credentials.py <path-to-service-account.json>")
        print("\nExample:")
        print("  python setup_gee_credentials.py ./credentials/service-account.json")
        sys.exit(1)
    
    json_path = sys.argv[1]
    
    if not os.path.exists(json_path):
        print(f"❌ Error: File not found: {json_path}")
        sys.exit(1)
    
    # Verify first
    if verify_service_account(json_path):
        # Convert to base64
        convert_json_to_base64(json_path)


