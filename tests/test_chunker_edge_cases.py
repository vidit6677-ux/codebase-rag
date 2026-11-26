from backend.chunker import MAX_CLASS_LINES, chunk_file, strip_comments


def write(tmp_path, code):
    path = tmp_path / "sample.cpp"
    path.write_text(code)
    return str(path)


def test_strip_comments_keeps_urls_inside_strings():
    cleaned = strip_comments('auto url = "http://example.com"; // trailing comment\n')
    assert "trailing" not in cleaned
    assert cleaned.count('"') == 2  # string literal kept intact, not cut at '//'


def test_strip_comments_preserves_line_count():
    src = "int a;\n/* one\ntwo\nthree */\nint b;\n"
    assert strip_comments(src).count("\n") == src.count("\n")


def test_braces_inside_strings_do_not_break_blocks(tmp_path):
    code = (
        "void open_brace() {\n"
        '    const char* s = "{";\n'
        "    char c = '{';\n"
        "}\n"
        "\n"
        "int after() {\n"
        "    return 1;\n"
        "}\n"
    )
    chunks = [c for c in chunk_file(write(tmp_path, code)) if c.kind == "function"]
    spans = [(c.start_line, c.end_line) for c in chunks]
    assert spans == [(1, 4), (6, 8)]


def test_nested_braces_stay_in_one_function(tmp_path):
    code = (
        "int f(int x) {\n"
        "    if (x) {\n"
        "        for (;;) { break; }\n"
        "    }\n"
        "    return x;\n"
        "}\n"
    )
    chunks = [c for c in chunk_file(write(tmp_path, code)) if c.kind == "function"]
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 6)]


def test_control_flow_is_not_treated_as_a_function(tmp_path):
    code = "if (ready) {\n    start_engine_now();\n}\n"
    assert all(c.kind != "function" for c in chunk_file(write(tmp_path, code)))


def test_template_function_is_chunked(tmp_path):
    code = (
        "template<typename T>\n"
        "T twice(const T& value) {\n"
        "    return value + value;\n"
        "}\n"
    )
    chunks = chunk_file(write(tmp_path, code))
    assert any(c.kind == "function" and "twice" in c.text for c in chunks)


def test_huge_class_is_split_into_methods(tmp_path):
    body = "".join(f"    int method_{i}() {{\n        return {i};\n    }}\n" for i in range(MAX_CLASS_LINES))
    code = "class Big {\npublic:\n" + body + "};\n"
    chunks = chunk_file(write(tmp_path, code))
    assert not any(c.kind == "class" for c in chunks)
    methods = [c for c in chunks if c.kind == "function"]
    assert len(methods) == MAX_CLASS_LINES
    assert "method_0" in methods[0].text
