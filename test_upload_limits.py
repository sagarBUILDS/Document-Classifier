#!/usr/bin/env python3
"""
Test script for file upload limits and multiple file handling
"""

import requests
import os
import tempfile
import sys

def create_test_file(size_mb, filename):
    """Create a test file of specified size in MB"""
    size_bytes = int(size_mb * 1024 * 1024)
    with open(filename, 'wb') as f:
        f.write(b'A' * size_bytes)
    return filename

def test_upload_limits():
    """Test the upload limits"""
    print("=" * 60)
    print("TESTING FILE UPLOAD LIMITS")
    print("=" * 60)
    
    base_url = "http://127.0.0.1:5000"
    
    try:
        # Test 1: Single large file (should fail)
        print("\n1. Testing single large file (25MB - should fail)")
        large_file = create_test_file(25, "test_large.txt")
        
        try:
            with open(large_file, 'rb') as f:
                response = requests.post(
                    f"{base_url}/api/upload",
                    files={'files[]': f},
                    timeout=30
                )
            print(f"Status: {response.status_code}")
            print(f"Response: {response.text}")
        except Exception as e:
            print(f"Error: {e}")
        finally:
            if os.path.exists(large_file):
                os.remove(large_file)
        
        # Test 2: Multiple small files (should succeed)
        print("\n2. Testing multiple small files (5 x 2MB - should succeed)")
        test_files = []
        
        try:
            for i in range(5):
                filename = f"test_small_{i}.txt"
                create_test_file(2, filename)
                test_files.append(filename)
            
            files = [('files[]', open(f, 'rb')) for f in test_files]
            response = requests.post(
                f"{base_url}/api/upload",
                files=files,
                timeout=30
            )
            
            # Close file handles
            for _, file_handle in files:
                file_handle.close()
            
            print(f"Status: {response.status_code}")
            if response.status_code == 200:
                data = response.json()
                print(f"Successful uploads: {data.get('summary', {}).get('successful', 0)}")
                print(f"Failed uploads: {data.get('summary', {}).get('failed', 0)}")
            else:
                print(f"Response: {response.text}")
                
        except Exception as e:
            print(f"Error: {e}")
        finally:
            for filename in test_files:
                if os.path.exists(filename):
                    os.remove(filename)
        
        # Test 3: Too many files (should fail)
        print("\n3. Testing too many files (15 files - should fail)")
        test_files = []
        
        try:
            for i in range(15):
                filename = f"test_many_{i}.txt"
                create_test_file(0.5, filename)  # 0.5MB each
                test_files.append(filename)
            
            files = [('files[]', open(f, 'rb')) for f in test_files]
            response = requests.post(
                f"{base_url}/api/upload",
                files=files,
                timeout=30
            )
            
            # Close file handles
            for _, file_handle in files:
                file_handle.close()
            
            print(f"Status: {response.status_code}")
            print(f"Response: {response.text}")
                
        except Exception as e:
            print(f"Error: {e}")
        finally:
            for filename in test_files:
                if os.path.exists(filename):
                    os.remove(filename)
        
        # Test 4: Valid multiple files (should succeed)
        print("\n4. Testing valid multiple files (3 x 5MB - should succeed)")
        test_files = []
        
        try:
            for i in range(3):
                filename = f"test_valid_{i}.txt"
                create_test_file(5, filename)
                test_files.append(filename)
            
            files = [('files[]', open(f, 'rb')) for f in test_files]
            response = requests.post(
                f"{base_url}/api/upload",
                files=files,
                timeout=60  # Longer timeout for larger files
            )
            
            # Close file handles
            for _, file_handle in files:
                file_handle.close()
            
            print(f"Status: {response.status_code}")
            if response.status_code == 200:
                data = response.json()
                print(f"Successful uploads: {data.get('summary', {}).get('successful', 0)}")
                print(f"Failed uploads: {data.get('summary', {}).get('failed', 0)}")
            else:
                print(f"Response: {response.text}")
                
        except Exception as e:
            print(f"Error: {e}")
        finally:
            for filename in test_files:
                if os.path.exists(filename):
                    os.remove(filename)
        
    except Exception as e:
        print(f"General error: {e}")
    
    print("\n" + "=" * 60)
    print("TESTING COMPLETED")
    print("=" * 60)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--server-check":
        # Just check if server is running
        try:
            response = requests.get("http://127.0.0.1:5000/", timeout=5)
            print(f"Server is running (Status: {response.status_code})")
        except:
            print("Server is not running. Please start the Flask app first.")
            print("Run: python app.py")
            sys.exit(1)
    else:
        test_upload_limits()