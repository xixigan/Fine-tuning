import json

def transform_json_fields():
    # Read the original JSON file
    with open('d:\\code_project\\datawhale\\Fine-tuning\\Chat-HuanHuan\\huanhuan.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f'Processing {len(data)} records...')
    
    # Transform the data: move instruction content to input, remove original input field
    transformed_data = []
    for i, item in enumerate(data):
        # Create new item with instruction content moved to input, and keeping output
        new_item = {
            'input': item.get('instruction', ''),  # Move instruction content to input
            'output': item.get('output', '')      # Keep output as is
        }
        transformed_data.append(new_item)
        
        # Print progress every 1000 records
        if (i + 1) % 1000 == 0:
            print(f'Transformed {i + 1}/{len(data)} records')
    
    # Write the transformed data back to the file
    with open('d:\\code_project\\datawhale\\Fine-tuning\\Chat-HuanHuan\\huanhuan.json', 'w', encoding='utf-8') as g:
        json.dump(transformed_data, g, ensure_ascii=False, indent=2)
    
    print('File transformed successfully!')

if __name__ == "__main__":
    transform_json_fields()