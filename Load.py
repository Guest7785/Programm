import json
def load():
    with open('training_data.json', 'r', encoding='utf-8') as f:
        loaded_data = json.load(f)
    return loaded_data

def set():
    with open('setting.json', 'r', encoding='utf-8') as f:
        set_data = json.load(f)
    return set_data
