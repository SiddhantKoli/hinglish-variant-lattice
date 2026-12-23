// Hinglish variant-lattice search on Tantivy (fork addition by Siddhant Koli).
//
// Documents are indexed with spelling variants (budget B=2 per term,
// identity included), so a query spelled `nhi` finds a document spelled
// `nahi`, and `gana` finds `gaana`. See `hinglish/README.md` for the
// honest claim, baselines and synthetic evaluation. Tantivy itself is
// MIT-licensed work by quickwit-oss; only this filter/example are new.
use tantivy::collector::TopDocs;
use tantivy::query::{BooleanQuery, Occur, QueryParser, TermQuery};
use tantivy::schema::*;
use tantivy::tokenizer::{
    hinglish_variant_lattice, HinglishVariantFilter, LowerCaser, SimpleTokenizer, TextAnalyzer,
};
use tantivy::{doc, Index, IndexWriter};

fn main() -> tantivy::Result<()> {
    let mut schema_builder = Schema::builder();
    let text_field_indexing = TextFieldIndexing::default()
        .set_tokenizer("hinglish_b2")
        .set_index_option(IndexRecordOption::WithFreqsAndPositions);
    let text_options = TextOptions::default()
        .set_indexing_options(text_field_indexing)
        .set_stored();
    let body = schema_builder.add_text_field("body", text_options);
    let schema = schema_builder.build();

    let index = Index::create_in_ram(schema.clone());
    let hinglish = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(LowerCaser)
        .filter(HinglishVariantFilter::with_budget(2))
        .build();
    index.tokenizers().register("hinglish_b2", hinglish);

    let mut index_writer: IndexWriter = index.writer(50_000_000)?;
    index_writer.add_document(doc!(body => "woh aaj nahi aaya, gaana accha hai"))?;
    index_writer.add_document(doc!(body => "baarish mein chhata le jana"))?;
    index_writer.add_document(doc!(body => "kal school jana hai"))?;
    index_writer.add_document(doc!(body => "mujhe chaiye kal subah jaldi uthna"))?;
    index_writer.commit()?;

    let reader = index.reader()?;
    let searcher = reader.searcher();
    let query_parser = QueryParser::for_index(&index, vec![body]);

    // Query-time lattice expansion: `nhi` -> SHOULD(nhi, nahi). The query
    // parser alone would require every emitted token, so expand manually.
    let nhi_query = BooleanQuery::new(
        hinglish_variant_lattice("nhi", 2)
            .into_iter()
            .map(|(variant, _p)| {
                (
                    Occur::Should,
                    Box::new(TermQuery::new(
                        Term::from_field_text(body, &variant),
                        IndexRecordOption::Basic,
                    )) as Box<dyn tantivy::query::Query>,
                )
            })
            .collect(),
    );
    let top_docs = searcher.search(&nhi_query, &TopDocs::with_limit(10).order_by_score())?;
    println!(
        "query \"nhi\" (lattice-expanded): {} hit(s)",
        top_docs.len()
    );
    for (_, doc_address) in top_docs {
        let retrieved_doc: TantivyDocument = searcher.doc(doc_address)?;
        println!("  {}", retrieved_doc.to_json(&schema));
    }

    for q in ["gana acha", "barish chata", "chahiye"] {
        let query = query_parser.parse_query(q)?;
        let top_docs = searcher.search(&query, &TopDocs::with_limit(10).order_by_score())?;
        println!("query {q:?}: {} hit(s)", top_docs.len());
        for (_, doc_address) in top_docs {
            let retrieved_doc: TantivyDocument = searcher.doc(doc_address)?;
            println!("  {}", retrieved_doc.to_json(&schema));
        }
    }
    Ok(())
}
