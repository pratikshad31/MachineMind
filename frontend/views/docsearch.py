import streamlit as st

import mm_charts
import mm_ui

mm_ui.page_header("Maintenance Document Search")
c = mm_ui.client()
health = mm_ui.require_api()
st.caption("Semantic search over the maintenance knowledge base. The documents are general guidance "
           "(currently synthetic) and are not specific to any machine.")
if not health["model_loaded"]:
    st.warning("The retriever is part of the model resources, which are not loaded.")
    mm_ui.stop_with_footer()

q = st.text_input("Question", max_chars=300, placeholder="e.g. why does torque rise as the tool wears?")
col1, col2 = st.columns(2)
mt = col1.selectbox("Machine type filter", ["any", "machining", "general"])
k = col2.slider("Passages to retrieve", 1, 10, 4)



if st.button("Search", type="primary", disabled=len(q.strip()) < 2):
    res = mm_ui.api_call(
        c.search_documents,
        q.strip(),
        None if mt == "any" else mt,
        k
    )

    if res is not None:
        best = res.get("best_similarity")
        st.caption(
            f"Best similarity: {best:.2f}"
            if best is not None else "Best similarity: n/a"
        )

        hits = []
        for item in res.get("results", []):
            metadata = item.get("metadata") or {}
            citation = item.get("citation") or {}

            hits.append({
                "doc_id": metadata.get("doc_id", citation.get("doc_id", "n/a")),
                "title": metadata.get("title", citation.get("title", "Untitled")),
                "section": metadata.get("section", citation.get("section", "n/a")),
                "similarity": item.get("similarity", 0.0),
                "text": item.get("text", ""),
                "citation": (
                    f"{citation.get('doc_id', 'n/a')} · "
                    f"{citation.get('source', 'Synthetic document')} · "
                    f"{citation.get('section', 'n/a')}"
                )
            })

        if not res.get("sufficient", False):
            st.warning("No sufficiently relevant maintenance documents were found.")
        elif hits:
            st.success("Relevant maintenance passages were found.")
            st.plotly_chart(mm_charts.similarity_bars(hits))

        for h in hits:
            with st.container(border=True):
                st.markdown(
                    f"**{mm_ui.md_escape(h['title'])}** · "
                    f"section: {mm_ui.md_escape(h['section'])} · "
                    f"similarity {h['similarity']:.2f}"
                )
                st.text(h["text"])
                st.caption(h["citation"])

        st.caption(
            "'Sufficient' means the passages are topically related. "
            "It does not guarantee that they answer the exact question."
        )



with st.expander("Indexed documents"):
    docs = mm_ui.api_call(c.list_documents) or []
    if docs:
        st.dataframe(docs)
    else:
        st.write("No document metadata in the database yet. Run `python scripts/sync_documents.py`.")
mm_ui.footer()