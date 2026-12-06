import json
from pathlib import Path
import sys

INPUT_FILE = Path(__file__).resolve().parent / 'rag_json' / 'all_chunks.jsonl'

class NumericalLookup:
    def __init__(self, file_path=INPUT_FILE):
        self.chunks = {}
        with open(file_path, encoding='utf-8') as file:
            for line in file:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                chunk_id = chunk['id']
                if chunk_id in self.chunks:
                    raise ValueError(f'Duplicate chunk ID: {chunk_id}')
                self.chunks[chunk_id] = chunk

    def get_chunk(self, chunk_id):
        return self.chunks[chunk_id]

    def get_metadata(self, chunk_id):
        return self.get_chunk(chunk_id)['metadata']

    def get_data(self, chunk_id):
        return self.get_chunk(chunk_id).get('data', {})

    def list_tables(self, chunk_id):
        return list(self.get_data(chunk_id).get('tables', {}))

    def get_table(self, chunk_id, table_name):
        tables = self.get_data(chunk_id).get('tables', {})
        if table_name not in tables:
            raise KeyError(f'Table {table_name!r} not found. Available: {list(tables)}')
        return tables[table_name]

if __name__ == '__main__':
    lookup = NumericalLookup()
    chunk_id = sys.argv[1] if len(sys.argv) > 1 else 'gf180mcu_fd_ip_sram__sram64x8m8wm1__tt_025C_1v80::timing_arc::CEN::setup_rising::0'
    print('Loaded chunks:', len(lookup.chunks))
    print('Chunk ID:', chunk_id)
    print('Available tables:', lookup.list_tables(chunk_id))
    print(json.dumps(lookup.get_table(chunk_id, 'rise_constraint'), indent=2))
