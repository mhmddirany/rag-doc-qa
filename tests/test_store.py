from app.loaders import Page


def test_add_list_and_count(store):
    n = store.add_document("a.txt", [Page("Cats are small furry animals. " * 40)], 200, 20)
    assert n > 1
    assert store.count() == n
    docs = store.list_documents()
    assert [(d.source, d.chunks) for d in docs] == [("a.txt", n)]


def test_re_adding_a_source_replaces_it(store):
    store.add_document("a.txt", [Page("old content " * 100)], 200, 20)
    n = store.add_document("a.txt", [Page("new content")], 200, 20)
    assert n == 1
    assert store.count() == 1
    assert store.search("content", 5)[0].text == "new content"


def test_delete(store):
    store.add_document("a.txt", [Page("alpha")], 200, 20)
    store.add_document("b.txt", [Page("beta")], 200, 20)
    assert store.delete_document("a.txt") == 1
    assert store.delete_document("missing.txt") == 0
    assert [d.source for d in store.list_documents()] == ["b.txt"]


def test_search_ranks_relevant_chunk_first_and_keeps_metadata(store):
    store.add_document("pets.txt", [Page("Dogs need daily walks and fresh water.")], 200, 20)
    store.add_document(
        "finance.pdf",
        [Page("Quarterly revenue grew by twelve percent.", page=3)],
        200,
        20,
    )
    results = store.search("How much did revenue grow this quarter?", 2)
    top = results[0]
    assert top.source == "finance.pdf"
    assert top.page == 3
    assert top.score > results[1].score


def test_search_on_empty_store(store):
    assert store.search("anything", 5) == []
