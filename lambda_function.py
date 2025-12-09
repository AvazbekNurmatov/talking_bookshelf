import json
import boto3
from urllib.parse import unquote

s3 = boto3.client('s3')
BUCKET_NAME = 'books-of-many-kinds'

def lambda_handler(event, context):
    print("Event:", json.dumps(event))
    
    # 1. Enable CORS (Required for your website to talk to Lambda)
    headers = {
        'Access-Control-Allow-Origin': '*',
        'Access-Control-Allow-Headers': 'Content-Type',
        'Access-Control-Allow-Methods': 'GET, OPTIONS'
    }
    
    # 2. Handle OPTIONS preflight (Browser check)
    if event.get('httpMethod') == 'OPTIONS' or event.get('requestContext', {}).get('http', {}).get('method') == 'OPTIONS':
        return {
            'statusCode': 200,
            'headers': headers,
            'body': ''
        }
    
    # 3. Get path and parameters
    path = event.get('rawPath') or event.get('path', '/')
    query_params = event.get('queryStringParameters') or {}
    
    print(f"Path: {path}, Query: {query_params}")
    
    # ---------------------------------------------------------
    # ROUTE A: LIST BOOKS (The "Apple-style" JSON data)
    # ---------------------------------------------------------
    if 'list-type' in query_params:
        try:
            prefix = query_params.get('prefix', 'books/')
            max_keys = int(query_params.get('max-keys', '1000'))
            
            print(f"Listing S3 objects with prefix: {prefix}")
            
            response = s3.list_objects_v2(
                Bucket=BUCKET_NAME,
                Prefix=prefix,
                MaxKeys=max_keys
            )
            
            items = response.get('Contents', [])
            print(f"Found {len(items)} items")
            
            # Create a clean list of data for the website
            book_list = []
            for item in items:
                # Skip the folder itself
                if item['Key'].endswith('/'):
                    continue
                
                # Clean up the name for display
                # e.g., "books/My_Book.pdf" -> "My Book"
                display_name = item['Key'].replace('books/', '').replace('_', ' ').replace('.pdf', '')
                
                book_list.append({
                    'key': item['Key'],
                    'name': display_name,
                    'size_bytes': item['Size'],
                    'last_modified': item['LastModified'].isoformat()
                })
            
            # Return JSON list
            return {
                'statusCode': 200,
                'headers': {**headers, 'Content-Type': 'application/json'},
                'body': json.dumps(book_list)
            }
            
        except Exception as e:
            print(f"Error listing: {e}")
            import traceback
            traceback.print_exc()
            return {
                'statusCode': 500,
                'headers': headers,
                'body': json.dumps({'error': str(e)})
            }
    
    # ---------------------------------------------------------
    # ROUTE B: GET SINGLE BOOK URL
    # ---------------------------------------------------------
    elif path and path != '/' and path != '':
        try:
            # Remove leading slash and decode URL (e.g. %20 -> space)
            key = unquote(path.lstrip('/'))
            
            if not key:
                return {
                    'statusCode': 400,
                    'headers': headers,
                    'body': json.dumps({'error': 'No file specified'})
                }
            
            print(f"Generating presigned URL for key: {key}")
            
            # Generate presigned URL (valid for 1 hour)
            presigned_url = s3.generate_presigned_url(
                'get_object',
                Params={
                    'Bucket': BUCKET_NAME,
                    'Key': key,
                    'ResponseContentType': 'application/pdf',
                    'ResponseContentDisposition': 'inline'
                },
                ExpiresIn=3600
            )
            
            # Return the URL in a JSON object (The frontend will open this)
            return {
                'statusCode': 200,
                'headers': {**headers, 'Content-Type': 'application/json'},
                'body': json.dumps({'url': presigned_url})
            }
            
        except Exception as e:
            print(f"Error generating URL: {e}")
            import traceback
            traceback.print_exc()
            return {
                'statusCode': 500,
                'headers': headers,
                'body': json.dumps({'error': str(e)})
            }
    
    # ---------------------------------------------------------
    # ROUTE C: ROOT / HELP
    # ---------------------------------------------------------
    else:
        return {
            'statusCode': 200,
            'headers': {**headers, 'Content-Type': 'application/json'},
            'body': json.dumps({
                'message': 'Book Library API',
                'usage': {
                    'list_books': '?list-type=2&prefix=books/',
                    'get_book': '/books/yourfile.pdf'
                }
            })
        }
