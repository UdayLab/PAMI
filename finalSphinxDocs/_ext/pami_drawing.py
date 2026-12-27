"""Draw the example of an algorithm: its data, its thresholds and its patterns, as HTML.

``picture("PAMI.frequentPattern.basic.Apriori.Apriori")`` reads the section *Examples* of the class, which the tests of PAMI
run, and draws the database, the call and the printed patterns. Below them stand the format of the input, every threshold
with its meaning and its valid values, and the columns of the output, all from the docstring. The script
``_static/pami-pictures.js`` shows the patterns one after another and marks the rows of the data in which the chosen one
occurs.

Only the statements before the call of the algorithm are run, in a temporary folder. They create the data; those of the
association rules also mine the frequent patterns that they need.
"""
import ast
import contextlib
import doctest
import html
import io
import os
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROWS, PATTERNS = 8, 8                                     # the largest numbers that are drawn
FAMILY = re.compile(r'PAMI\.(\w+)\.')


def _class(name):
    """The class ``PAMI.<family>.<...>.<Module>.<Class>``, parsed without importing it."""
    module, _, cls = name.rpartition('.')
    path = ROOT / (module.replace('.', '/') + '.py')
    if not path.is_file():
        return None
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return node
    return None


def _docstring(name):
    node = _class(name)
    return node and ast.get_docstring(node)


def _positional(name):
    """The names of the positional parameters of the constructor, if the class defines one."""
    for node in _class(name).body:
        if isinstance(node, ast.FunctionDef) and node.name == '__init__':
            return [argument.arg for argument in node.args.args[1:]]
    return []


def _example(name):
    """The arguments of the first call and the lines printed after it: ([(name or None, value)], [line]), or None."""
    cls, names, arguments, lines = name.rpartition('.')[2], {}, None, []
    folder = os.getcwd()
    with tempfile.TemporaryDirectory() as empty:
        os.chdir(empty)
        try:
            for example in doctest.DocTestParser().get_examples(_docstring(name) or ''):
                tree = ast.parse(example.source)
                call = next((node for node in ast.walk(tree) if isinstance(node, ast.Call)
                             and isinstance(node.func, ast.Name) and node.func.id == cls), None)
                if arguments is None and call is None:
                    if f'import {cls}' in example.source:
                        continue
                    with contextlib.redirect_stdout(io.StringIO()):
                        exec(compile(tree, name, 'exec'), names)    # the data of the example in this repository
                elif arguments is None:
                    arguments = []
                    order = _positional(name) + [None] * len(call.args)
                    for key, node in list(zip(order, call.args)) + [(k.arg, k.value) for k in call.keywords]:
                        value = eval(compile(ast.Expression(node), name, 'eval'), names)
                        if isinstance(value, str) and os.path.isfile(value):
                            value = _File(value, Path(value).read_text(encoding='utf-8'))
                        arguments.append((key, value))
                elif call is not None:
                    break
                elif example.want and not lines and 'mine()' not in example.source and 'shape' not in example.source \
                        and 'successfully' not in example.want:
                    lines = example.want.rstrip().split('\n')
        except Exception as error:                        # an example without a drawable database
            print(f'pami_pictures: no picture of {name}: {error!r}')
            return None
        finally:
            os.chdir(folder)
    return (arguments, lines) if arguments else None


class _File:
    def __init__(self, name, text):
        self.name, self.text = name, text


def _cell(value):
    return [str(item) for item in value] if isinstance(value, (list, tuple, set)) else str(value)


def _table(value, sep):
    """(title, columns, rows of cells); a cell is a list of items or a text."""
    if isinstance(value, _File):
        lines = [line for line in value.text.split('\n') if line]
        rows = []
        for line in lines:
            parts = line.split(':') if re.search(r':[\d.]', line) else [line]
            split = [part.split(sep) if sep in part else part.split('\t') if '\t' in part or 'Point' in part
                     else part.split() for part in parts]
            rows.append([part if len(part) > 1 or number == 0 else part[0] for number, part in enumerate(split)])
        return value.name, None, rows
    if hasattr(value, 'columns') and all(str(kind).startswith('int') for kind in value.dtypes) \
            and set(value.to_numpy().ravel()) == {0, 1}:
        rows = [[item for item in value.columns if row[item]] for _, row in value.iterrows()]
        return 'one column per item, 1 = it occurs', [], [[row] for row in rows]
    if hasattr(value, 'columns'):
        columns = [str(column) for column in value.columns]
        return None, columns, [[_cell(row[column]) for column in value.columns] for _, row in value.iterrows()]
    return None


def _key(token):
    """The item of a token of an uncertain database, such as a(0.9)."""
    return re.sub(r'^(\w+)\([\d.]+\)$', r'\1', token)


def _items(line, known, sequence=False):
    """The items of the pattern in a printed line; a region of a fuzzy item that the data lack stands for the item."""
    if sequence:
        return re.findall(r'-1|[A-Za-z]\w*', line.replace('\\t', ' ').rpartition(' ')[0])
    quoted = re.findall(r"'([^']*)'", line)
    if any(text in known for text in quoted):
        found = [token for text in quoted for token in ([text] if text in known else re.split(r'(?:\\t|\s)+', text))]
    elif quoted:
        found = [token for text in quoted for token in re.split(r'(?:\\t|\s)+', text)]
    else:
        found = re.split(r'[\s,()\[\]]+', line.rpartition(' ')[0] or line)
    found = [item if item in known else item.partition('.')[0] for item in found]
    return [item for item in found if item in known]


def _elements(tokens):
    """The itemsets of a sequence, which -1 separates."""
    result = [set()]
    for token in tokens:
        if token == '-2':
            continue
        if token == '-1':
            result.append(set())
        else:
            result[-1].add(token)
    return [element for element in result if element]


def _within(pattern, sequence):
    """True if the sequence contains the pattern in its order."""
    place = 0
    for element in sequence:
        if place < len(pattern) and pattern[place] <= element:
            place += 1
    return place == len(pattern)


def _lines(printed):
    """The printed lines; a printed list of pairs or dict of patterns becomes one line per pattern."""
    try:
        value = ast.literal_eval('\n'.join(printed))
    except (ValueError, SyntaxError):
        return printed
    pairs = list(value.items()) if isinstance(value, dict) else value
    if isinstance(pairs, list) and pairs and all(isinstance(pair, tuple) and len(pair) == 2 for pair in pairs):
        return [f'{pattern!r} {measure}' for pattern, measure in pairs]
    return printed


def _shown(line, pattern, sequence, rule=False):
    """A printed line in words: the items of the pattern, and its measures."""
    line = line.replace('\\t', ' ')
    if not sequence:                                      # with the regions of fuzzy items, as in a.L
        pattern = [(re.search(rf'(?<!\w){re.escape(item)}(?:\.[A-Z]\w*)?', line) or [item])[0] for item in pattern]
    end = 0
    for item in pattern:
        end = max(end, line.find(item, end) + len(item))
    rest = re.sub(r"""^(?:\\t|["',)\]\s:]|-[12]\b)+""", '', line[end:] + ' ').strip(" '")
    words = ' &rarr; '.join(' '.join(map(html.escape, sorted(element))) for element in _elements(pattern)) if sequence \
        else ' + '.join(map(html.escape, pattern))
    if rule:
        words = ' &rarr; '.join(html.escape(' + '.join(re.findall(r"'([^']*)'", side))) for side in line.split('->'))
    rest = re.sub(r'\d+\.\d{4,}', lambda number: f'{float(number.group()):.3f}', rest)
    return f'<b>{words}</b> <span>{html.escape(rest.strip("[]").replace("], [", "] ["))}</span>' if rest else f'<b>{words}</b>'


def _occurs(family, pattern, row):
    if not pattern:
        return False
    if family == 'coveragePattern':
        return bool(set(pattern) & set(row))
    row = [_key(token) for token in row]
    if 'equential' in family or 'Sequence' in family:
        return _within(_elements(pattern), _elements(row))
    return set(pattern) <= set(row)


def _graphs(text):
    """The graphs of a file as drawings: vertices on a circle, with their labels, and the labelled edges."""
    from math import cos, pi, sin

    drawn = []
    for part in re.split(r'^t # ', text, flags=re.M)[1:]:
        lines = [line.split() for line in part.strip().split('\n')]
        vertices = [line for line in lines[1:] if line[0] == 'v']
        size, turn = (0 if len(vertices) == 1 else 40), (0 if len(vertices) == 2 else -pi / 2)
        place = {line[1]: (70 + size * cos(2 * pi * n / len(vertices) + turn), 58 + size * sin(2 * pi * n / len(vertices) + turn))
                 for n, line in enumerate(vertices)}
        shapes = ''
        for line in lines[1:]:
            if line[0] == 'e':
                (x, y), (u, v) = place[line[1]], place[line[2]]
                shapes += (f'<line x1="{x:.0f}" y1="{y:.0f}" x2="{u:.0f}" y2="{v:.0f}"/>'
                           f'<text x="{(x + u) / 2 + 8:.0f}" y="{(y + v) / 2 - 7:.0f}">{html.escape(line[-1])}</text>')
        for line in vertices:
            x, y = place[line[1]]
            shapes += (f'<circle cx="{x:.0f}" cy="{y:.0f}" r="13"/><text class="vertex" x="{x:.0f}" y="{y + 5:.0f}">'
                       f'{html.escape(line[2])}</text>')
        drawn.append(f'<figure><svg viewBox="0 0 140 120" role="img" aria-label="graph {lines[0][0]}">{shapes}</svg>'
                     f'<figcaption>{f"support {lines[0][2]}" if "*" in lines[0] else f"graph {lines[0][0]}"}</figcaption></figure>')
    return ''.join(drawn)


def _chips(items):
    return ''.join(f'<span class="pami-item" data-item="{html.escape(_key(item), quote=True)}">{html.escape(item)}</span>'
                   for item in items if item != '-1') if '-1' not in items else ' <b>&rarr;</b> '.join(
        '<span class="pami-element">' + _chips(sorted(element)) + '</span>' for element in _elements(items))


def _main(table):
    """The place of the column with the items in a table of transactions."""
    lists = [number for number, cell in enumerate(table[2][0]) if isinstance(cell, list)]
    return next((number for number in lists if not all(re.fullmatch(r'[\d.]+', item) for item in table[2][0][number])),
                lists[0] if lists else None)


def _rows(table, family, patterns):
    title, columns, rows = table
    place = _main(table)
    head = f'<tr>{"".join(f"<th>{html.escape(column)}</th>" for column in columns)}</tr>' if columns else ''
    body = ''
    for row in rows[:ROWS]:
        hits = [str(number) for number, pattern in enumerate(patterns) if place is not None
                and _occurs(family, pattern, row[place])]
        cells = ''.join(f'<td>{_chips(cell) if number == place else html.escape(", ".join(cell) if isinstance(cell, list) else cell)}</td>'
                        for number, cell in enumerate(row))
        body += f'<tr data-in="{" ".join(hits)}">{cells}</tr>'
    more = f'<p>... and {len(rows) - ROWS} more rows</p>' if len(rows) > ROWS else ''
    return (f'<h5>{html.escape(title)}</h5>' if title else '') + f'<div class="pami-scroll"><table>{head}{body}</table></div>{more}'


def _constraints(name, output):
    """The input, the thresholds and the output of an algorithm as a table: what each is, and its valid values."""
    text = _docstring(name) or ''
    described = re.search(r'^Parameters\n-+\n(.*?)(?=^\w[\w ]*\n-{3,}$)', text, re.S | re.M)
    valid = re.search(r'^Validity constraints\n-+\n(.*?)(?=^\w[\w ]*\n-{3,}$|\Z)', text, re.S | re.M)
    if not described or not valid:
        return ''
    meaning = {}
    for part in re.finditer(r'^(\w+)(?:, \w+)* : [^\n]*\n((?:[ ]+[^\n]*\n|\n)+)', described.group(1), re.M):
        first = re.split(r'(?<=[a-z)`])[.:;] ', ' '.join(part.group(2).split()) + ' ')[0]
        meaning[part.group(1)] = first.rstrip('. ') + '.'
    rows = ''
    for names, rule in re.findall(r'^ *- ((?:``\w+``(?:, | and )?)+): (.*?)(?=^ *- |^ *$|\Z)', valid.group(1), re.S | re.M):
        for item in re.findall(r'``(\w+)``', names):
            if item in ('sep', 'timeout', 'memoryLimitMB', 'keepCandidates'):    # the same for all algorithms
                continue
            rows += f'<tr><th>{item}</th><td>{_plain(meaning.get(item, ""))}</td><td>{_plain(" ".join(rule.split()))}</td></tr>'
    if output:
        rows += f'<tr><th>output</th><td>One row per pattern.</td><td>columns {_plain(output)}</td></tr>'
    return ('<section class="pami-rules"><h4>Input, thresholds and output</h4><table><tr><td></td><td>What it is</td>'
            f'<td>What is valid</td></tr>{rows}</table></section>') if rows else ''


def _plain(text):
    """reStructuredText of a docstring as HTML."""
    text = re.sub(r'\s*\[\d+\]_', '', text)
    text = re.sub(r':\w+(?::\w+)?:`~?([^`<]*)(?:<[^`]*)?`', r'``\1``', html.escape(text, quote=False).replace('&lt;', '<'))
    text = re.sub(r'``([^`]*)``', r'<code>\1</code>', text.replace('<', '&lt;'))
    return re.sub(r'\*([^*\s][^*]*)\*', r'<i>\1</i>', text)


def picture(name, output=''):
    """The picture of an algorithm as HTML, or None if its docstring has neither data nor constraints."""
    drawn, rules = _drawing(name) or '', _constraints(name, output)
    if not drawn and not rules:
        return None
    return (f'<div class="pami-picture" role="group" aria-label="The example of {name.rpartition(".")[2]} as a picture">'
            f'{drawn}{rules}</div>')


def _drawing(name):
    """The data, the call and the patterns of the example."""
    example = _example(name)
    if example is None:
        return None
    arguments, lines = example
    family = FAMILY.match(name).group(1)
    sequence = 'equential' in family or 'Sequence' in family
    for _, value in arguments:
        if sequence and isinstance(value, _File):
            value.text = re.sub(r'\s*:\s*', ' -1 ', value.text)       # PrefixSpan separates the elements by a colon
    lines = [line.replace("':'", '-1') for line in lines] if sequence else _lines(lines)
    sep = next((value for key, value in arguments if key == 'sep'), '\t')
    graphs = [value for _, value in arguments if isinstance(value, _File) and value.text.startswith('t #')]
    tables = [table for _, value in arguments if not graphs for table in [_table(value, sep)] if table and table[2]]
    if not graphs and not tables:
        return None
    settings = [f'{key} = {value!r}' if key else repr(value) for key, value in arguments
                if not isinstance(value, _File) and not hasattr(value, 'columns') and key != 'sep']
    if tables and family == 'periodicFrequentPattern' and tables[0][1] is None and len(tables[0][2][0]) == 1:
        tables[0] = (tables[0][0], ['timestamp', 'items'], [[row[0][0], row[0][1:]] for row in tables[0][2]])
    place = _main(tables[0]) if tables else None
    known = {_key(item) for row in tables[0][2] for item in row[place]} if place is not None else set()
    if family in ('contiguousFrequentPattern', 'fuzzyPartialPeriodicPatterns', 'highUtilityPatternsInStreams') or graphs:
        known = set()                       # a pattern is not a set of items of one row
    patterns = [_items(line, known, sequence) if known else [] for line in lines]
    if graphs:
        data = f'<div class="pami-graphs">{_graphs(graphs[0].text)}</div>'
    else:
        data = _rows(tables[0], family, patterns[:PATTERNS]) + ''.join(
            f'<div class="pami-second">{_rows(table, family, [])}</div>' for table in tables[1:])
    marked = any(patterns[:PATTERNS])
    if lines and lines[0].startswith('t # '):
        return (_section('data', '1. The data', data) + _call(name, settings)
                + _section('found', '3. The result', f'<div class="pami-graphs">{_graphs(chr(10).join(lines))}</div>'))
    found = ''.join(
        f'<li><button type="button" data-items="{html.escape(chr(31).join(i for i in pattern if i != "-1"), quote=True)}">{_shown(line, pattern, sequence, family == "AssociationRules")}</button></li>'
        if marked and pattern else f'<li><span>{text}</span></li>'
        for line, pattern in zip(lines[:PATTERNS], patterns) for text in [html.escape(line)])
    if len(lines) > PATTERNS:
        found += f'<li><em>... and {len(lines) - PATTERNS} more</em></li>'
    word = 'at least one of its items' if family == 'coveragePattern' else 'it in this order' if sequence else 'all its items'
    rule = f'Choose a pattern: the marked rows contain {word}.' if marked else 'The output of the example below.'
    if 'aultTolerant' in family:
        rule += ' A fault-tolerant pattern may also count rows that lack some items.'
    if not lines:
        found, rule = '<li><span>not shown</span></li>', 'The example needs special hardware or software and is not run here.'
    return _section('data', '1. The data', data) + _call(name, settings) + _section(
        'found', '3. The result', f'<ul>{found}</ul><p>{rule}</p>')


def _section(kind, title, content):
    return f'<section class="pami-{kind}"><h4>{title}</h4>{content}</section>'


def _call(name, settings):
    return _section('call', '2. The algorithm', f'<strong>{name.rpartition(".")[2]}</strong>' + ''.join(
        f'<code>{html.escape(setting)}</code>' for setting in settings))
