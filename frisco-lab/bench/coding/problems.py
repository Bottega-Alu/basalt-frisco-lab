"""Coding bench problems: a spec the model sees, and hidden tests (run against the model's code, never shown to it)."""

PROBLEMS = [
    {"id": "duration", "fn": "parse_duration",
     "spec": "def parse_duration(s: str) -> int: parse durations like '1h30m15s', '45m', '2h', '90s', '1h5s' into total seconds. "
             "Units h, m, s appear at most once each, in that order, each with a positive integer. Surrounding whitespace is allowed. "
             "Raise ValueError for anything else (empty string, unknown unit, wrong order, repeated unit, missing number, '1.5h').",
     "tests": """
assert parse_duration('1h30m15s') == 5415
assert parse_duration('45m') == 2700
assert parse_duration(' 2h ') == 7200
assert parse_duration('1h5s') == 3605
assert parse_duration('90s') == 90
for bad in ['', 'h', '1x', '5m1h', '1h1h', '1.5h', '1 h', 'abc', 'm5']:
    try:
        parse_duration(bad); raise AssertionError('no error for %r' % bad)
    except ValueError:
        pass
"""},
    {"id": "intervals", "fn": "merge_intervals",
     "spec": "def merge_intervals(iv: list[tuple[int, int]]) -> list[tuple[int, int]]: merge overlapping or touching closed "
             "intervals (e.g. (1,3) and (3,5) merge; (1,2) and (3,4) do not). Input may be unsorted and empty; return sorted tuples.",
     "tests": """
assert merge_intervals([]) == []
assert merge_intervals([(5, 6), (1, 3), (2, 4)]) == [(1, 4), (5, 6)]
assert merge_intervals([(1, 3), (3, 5)]) == [(1, 5)]
assert merge_intervals([(1, 2), (3, 4)]) == [(1, 2), (3, 4)]
assert merge_intervals([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]
assert merge_intervals([(-5, -1), (-2, 0)]) == [(-5, 0)]
"""},
    {"id": "lru", "fn": "LRUCache",
     "spec": "class LRUCache: __init__(self, capacity: int); get(self, key) returns the value or -1 and marks the key as most "
             "recently used; put(self, key, value) inserts or updates (updating also marks it most recent) and evicts the least "
             "recently used key when over capacity. All operations O(1). Do not use functools.lru_cache.",
     "tests": """
c = LRUCache(2)
c.put(1, 1); c.put(2, 2)
assert c.get(1) == 1
c.put(3, 3)
assert c.get(2) == -1
c.put(4, 4)
assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4
c = LRUCache(2); c.put(1, 1); c.put(2, 2); c.put(1, 10); c.put(3, 3)
assert c.get(1) == 10 and c.get(2) == -1
c = LRUCache(1); c.put('a', 1); c.put('b', 2)
assert c.get('a') == -1 and c.get('b') == 2
"""},
    {"id": "roman", "fn": "to_roman",
     "spec": "Write two functions: to_roman(n: int) -> str for 1 <= n <= 3999 (raise ValueError outside the range) and "
             "from_roman(s: str) -> int that accepts only canonical numerals (raise ValueError for 'IIII', 'VV', 'IC', '', 'abc').",
     "tests": """
assert to_roman(1994) == 'MCMXCIV' and to_roman(3999) == 'MMMCMXCIX' and to_roman(4) == 'IV'
for n in range(1, 4000):
    assert from_roman(to_roman(n)) == n
for bad in [0, 4000, -1]:
    try:
        to_roman(bad); raise AssertionError(bad)
    except ValueError:
        pass
for bad in ['IIII', 'VV', 'IC', '', 'abc', 'MMMM', 'XM']:
    try:
        from_roman(bad); raise AssertionError(bad)
    except ValueError:
        pass
"""},
    {"id": "calc", "fn": "evaluate",
     "spec": "def evaluate(expr: str) -> float: evaluate an arithmetic expression with numbers (integers or decimals), + - * /, "
             "parentheses, unary minus and spaces, with the usual precedence and left associativity. Do not use eval, exec, "
             "compile or ast. Raise ValueError for malformed input (unbalanced parentheses, dangling operator, empty) and "
             "ZeroDivisionError for division by zero.",
     "tests": """
import math
for e, v in [('1 + 2 * 3', 7), ('(1 + 2) * 3', 9), ('10 / 4', 2.5), ('-3 + 5', 2), ('2 * -(3 + 1)', -8),
             ('8 - 3 - 2', 3), ('16 / 4 / 2', 2), ('1.5 * 2', 3), ('--2', 2), ('((7))', 7), ('2*(3+4)*5-1', 69)]:
    assert math.isclose(evaluate(e), v), (e, evaluate(e))
for bad in ['', '1 +', '(1 + 2', '1 + 2)', '* 3', '1 2']:
    try:
        evaluate(bad); raise AssertionError(bad)
    except ValueError:
        pass
try:
    evaluate('1/0'); raise AssertionError('div0')
except ZeroDivisionError:
    pass
"""},
    {"id": "toposort", "fn": "topo_order",
     "spec": "def topo_order(deps: dict[str, list[str]]) -> list[str]: deps maps a task to the tasks it depends on (which must "
             "come first). Tasks that appear only as dependencies are tasks too. Return the lexicographically smallest valid "
             "order. Raise ValueError if there is a cycle.",
     "tests": """
assert topo_order({}) == []
assert topo_order({'b': ['a'], 'c': ['a']}) == ['a', 'b', 'c']
assert topo_order({'c': ['b'], 'b': ['a'], 'd': []}) == ['a', 'b', 'c', 'd']
assert topo_order({'z': [], 'a': ['z'], 'm': []}) == ['m', 'z', 'a']
for cyc in [{'a': ['b'], 'b': ['a']}, {'a': ['a']}, {'a': ['b'], 'b': ['c'], 'c': ['a']}]:
    try:
        topo_order(cyc); raise AssertionError(cyc)
    except ValueError:
        pass
"""},
    {"id": "justify", "fn": "full_justify",
     "spec": "def full_justify(words: list[str], width: int) -> list[str]: greedy full text justification. Pack as many words "
             "per line as fit (single spaces minimum). Every line except the last is padded to exactly width by distributing "
             "extra spaces between words, giving the leftmost gaps one more when uneven; a line with a single word is "
             "left-aligned and padded with trailing spaces. The last line is left-aligned with single spaces and padded with "
             "trailing spaces to width. Every word is at most width long.",
     "tests": """
assert full_justify(['This', 'is', 'an', 'example', 'of', 'text', 'justification.'], 16) == \
    ['This    is    an', 'example  of text', 'justification.  ']
assert full_justify(['What', 'must', 'be', 'acknowledgment', 'shall', 'be'], 16) == \
    ['What   must   be', 'acknowledgment  ', 'shall be        ']
assert full_justify(['a'], 3) == ['a  ']
assert full_justify(['a', 'b', 'c', 'd'], 3) == ['a b', 'c d']
"""},
    {"id": "minwindow", "fn": "min_window",
     "spec": "def min_window(s: str, t: str) -> str: the shortest substring of s containing every character of t with "
             "multiplicity; if several have the minimum length return the leftmost; return '' if none or t is empty. "
             "Must run in O(len(s) + len(t)).",
     "tests": """
assert min_window('ADOBECODEBANC', 'ABC') == 'BANC'
assert min_window('a', 'a') == 'a'
assert min_window('a', 'aa') == ''
assert min_window('abc', '') == ''
assert min_window('aaflslflsldkalskaaa', 'aaa') == 'aaa'
assert min_window('abab', 'ab') == 'ab'
import time
big = 'x' * 200000 + 'abc'
t0 = time.time(); assert min_window(big, 'cba') == 'abc'; assert time.time() - t0 < 2
"""},
    {"id": "dijkstra", "fn": "shortest_path",
     "spec": "def shortest_path(edges: list[tuple[str, str, float]], src: str, dst: str) -> tuple[float, list[str]]: "
             "directed weighted graph with non-negative weights. Return (total cost, list of nodes from src to dst). "
             "If src == dst return (0, [src]). If dst is unreachable return (float('inf'), []).",
     "tests": """
E = [('a', 'b', 1), ('b', 'c', 2), ('a', 'c', 5), ('c', 'd', 1), ('b', 'd', 7)]
assert shortest_path(E, 'a', 'd') == (4, ['a', 'b', 'c', 'd'])
assert shortest_path(E, 'a', 'a') == (0, ['a'])
assert shortest_path(E, 'd', 'a') == (float('inf'), [])
assert shortest_path([('x', 'y', 0.5), ('y', 'z', 0.25)], 'x', 'z') == (0.75, ['x', 'y', 'z'])
assert shortest_path(E, 'a', 'zzz') == (float('inf'), [])
"""},
    {"id": "csvline", "fn": "parse_csv_line",
     "spec": "def parse_csv_line(line: str) -> list[str]: split one CSV line (RFC 4180 style) without the csv module. Fields "
             "are separated by commas; a field may be enclosed in double quotes, inside which commas are literal and a doubled "
             "quote \"\" is one quote. An empty line is one empty field. Raise ValueError for an unterminated quoted field or "
             "for characters after a closing quote other than a comma.",
     "tests": '''
assert parse_csv_line('a,b,c') == ['a', 'b', 'c']
assert parse_csv_line('') == ['']
assert parse_csv_line('a,,c,') == ['a', '', 'c', '']
assert parse_csv_line('"x,y",z') == ['x,y', 'z']
assert parse_csv_line('"he said ""hi""",2') == ['he said "hi"', '2']
assert parse_csv_line('""') == ['']
for bad in ['"abc', '"a"b,c']:
    try:
        parse_csv_line(bad); raise AssertionError(bad)
    except ValueError:
        pass
'''},
    {"id": "sudoku", "fn": "solve_sudoku",
     "spec": "def solve_sudoku(grid: list[list[int]]) -> list[list[int]] | None: 9x9 grid, 0 = empty. Return a new solved "
             "grid (do not mutate the input) or None if it has no solution (including inputs that already break the rules). "
             "Must solve hard puzzles in well under a second.",
     "tests": """
import copy, time
P = [[0,0,0,0,0,0,0,1,2],[0,0,0,0,3,5,0,0,0],[0,0,0,6,0,0,0,7,0],[7,0,0,0,0,0,3,0,0],[0,0,0,4,0,0,8,0,0],
     [1,0,0,0,0,0,0,0,0],[0,0,0,1,2,0,0,0,0],[0,8,0,0,0,0,0,4,0],[0,5,0,0,0,0,6,0,0]]
orig = copy.deepcopy(P)
t0 = time.time(); S = solve_sudoku(P); assert time.time() - t0 < 10
assert P == orig and S is not None
for i in range(9):
    assert sorted(S[i]) == list(range(1, 10)) and sorted(S[r][i] for r in range(9)) == list(range(1, 10))
for br in range(0, 9, 3):
    for bc in range(0, 9, 3):
        assert sorted(S[r][c] for r in range(br, br + 3) for c in range(bc, bc + 3)) == list(range(1, 10))
for r in range(9):
    for c in range(9):
        assert orig[r][c] == 0 or orig[r][c] == S[r][c]
bad = copy.deepcopy(orig); bad[0][0] = 1
assert solve_sudoku(bad) is None
"""},
    {"id": "flatten", "fn": "flatten",
     "spec": "Write flatten(d: dict) -> dict that turns nested dicts into one level with dot-joined keys "
             "({'a': {'b': 1}} -> {'a.b': 1}; empty nested dicts are kept as values, lists are values) and "
             "unflatten(d: dict) -> dict that reverses it. Raise ValueError in unflatten on conflicts like "
             "{'a': 1, 'a.b': 2}. Keys are strings without dots.",
     "tests": """
d = {'a': {'b': 1, 'c': {'d': [1, 2]}}, 'e': 3, 'f': {}}
f = flatten(d)
assert f == {'a.b': 1, 'a.c.d': [1, 2], 'e': 3, 'f': {}}
assert unflatten(f) == d
assert flatten({}) == {} and unflatten({}) == {}
for bad in [{'a': 1, 'a.b': 2}, {'a.b': 2, 'a': 1}]:
    try:
        unflatten(bad); raise AssertionError(bad)
    except ValueError:
        pass
"""},
]
