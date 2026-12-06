import re
import json
import sys

TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|/\*[\s\S]*?\*/|//[^\n]*|\\\r?\n|[{}();:,]|[^\s{}();:,"\\]+|[^\s]')

def tokenize(text):
    return [t for t in TOKEN.findall(text) if not t.startswith(('/*', '//')) and t not in ('\\\n', '\\\r\n')]

def parse(tokens):
    pos = 0
    def peek():
        return tokens[pos] if pos < len(tokens) else None
    def take(expected=None):
        nonlocal pos
        t = peek()
        if t is None or (expected is not None and t != expected):
            raise ValueError(f'Expected {expected}, got {t!r} at token {pos}')
        pos += 1
        return t
    def val(t):
        return t[1:-1] if t.startswith('"') and t.endswith('"') else t
    def block(nested=False):
        node = {}
        kinds = {}
        repeated = set()
        def store(name, value, kind):
            if name in kinds and kinds[name] != kind:
                raise ValueError(f'Conflicting kinds for {name}')
            kinds[name] = kind
            if kind == 'group':
                node.setdefault(name, []).append(value)
            elif name not in node:
                node[name] = value
            else:
                if name not in repeated:
                    node[name] = [node[name]]
                    repeated.add(name)
                node[name].append(value)
        while peek() not in (None, '}'):
            name = take()
            if peek() == ':':
                take(':'); parts = []
                while peek() != ';':
                    if peek() in (None, '{', '}'):
                        raise ValueError(f'Unterminated attribute {name}')
                    parts.append(val(take()))
                take(';'); store(name, ' '.join(parts), 'simple')
            elif peek() == '(':
                take('('); args = []
                while peek() != ')':
                    if peek() in (None, '{', '}', '(', ';'):
                        raise ValueError(f'Invalid arguments for {name}')
                    t = take()
                    if t != ',': args.append(val(t))
                take(')')
                if peek() == '{':
                    take('{'); child = block(True); take('}')
                    store(name, {'_args': args, **child}, 'group')
                else:
                    if peek() == ';': take(';')
                    elif not (name == 'values' and peek() == '}'):
                        raise ValueError(f'Missing semicolon after {name}')
                    store(name, args, 'complex')
            else:
                raise ValueError(f'Unexpected token {peek()!r} after {name}')
        if nested and peek() is None:
            raise ValueError('Unclosed group')
        return node
    tree = block()
    if pos != len(tokens): raise ValueError('Unprocessed tokens')
    return tree

if __name__ == '__main__':
    src, dst = sys.argv[1:3]
    with open(src, encoding='utf-8') as f: tree = parse(tokenize(f.read()))
    with open(dst, 'w', encoding='utf-8') as f: json.dump(tree, f, indent=2)
