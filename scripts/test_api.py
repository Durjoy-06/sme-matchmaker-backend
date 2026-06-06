# scripts/test_api.py
import urllib.request
import json
import time

API_URL = "http://127.0.0.1:8000/recommend"

def send_post_request(payload):
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        API_URL, 
        data=data, 
        headers={'Content-Type': 'application/json'}
    )
    try:
        with urllib.request.urlopen(req) as response:
            res_body = response.read().decode('utf-8')
            return response.getcode(), json.loads(res_body)
    except urllib.error.HTTPError as e:
        res_body = e.read().decode('utf-8')
        try:
            return e.code, json.loads(res_body)
        except:
            return e.code, res_body

def main():
    print("=== Testing FastAPI Recommendation API Endpoint ===")
    
    # Test 1: Recommend using database SME ID
    payload_id = {
        "sme_id": "sme_0c5c26",
        "top_n": 3
    }
    print(f"\n[Test 1] POST /recommend with database ID: {payload_id['sme_id']}...")
    code, res = send_post_request(payload_id)
    print(f"Status Code: {code}")
    print(json.dumps(res, indent=2))
    assert code == 200
    assert "recommendations" in res
    assert len(res["recommendations"]) == 3
    print("Test 1 passed!")
    
    # Test 2: Recommend using custom SME profile
    payload_profile = {
        "sme_profile": {
            "name": "Acme Biotech",
            "category": "Healthcare",
            "monthly_revenue": 120000,
            "current_funding": 800000,
            "roi_expectation": 22.5,
            "region": "Sylhet"
        },
        "top_n": 2
    }
    print(f"\n[Test 2] POST /recommend with custom SME profile: {payload_profile['sme_profile']['name']}...")
    code, res = send_post_request(payload_profile)
    print(f"Status Code: {code}")
    print(json.dumps(res, indent=2))
    assert code == 200
    assert "recommendations" in res
    assert len(res["recommendations"]) == 2
    print("Test 2 passed!")

    # Test 3: Validation error (missing all)
    payload_invalid = {
        "top_n": 2
    }
    print("\n[Test 3] POST /recommend with empty payload (expecting 400)...")
    code, res = send_post_request(payload_invalid)
    print(f"Status Code: {code}")
    print(json.dumps(res, indent=2))
    assert code == 400
    print("Test 3 passed!")

if __name__ == "__main__":
    main()
