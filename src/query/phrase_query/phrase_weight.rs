use super::PhraseScorer;
use crate::docset::SeekDangerResult;
use crate::fieldnorm::FieldNormReader;
use crate::index::SegmentReader;
use crate::postings::SegmentPostings;
use crate::query::bm25::Bm25Weight;
use crate::query::explanation::does_not_match;
use crate::query::weight::for_each_pruning_scorer;
use crate::query::{EmptyScorer, Explanation, Scorer, Weight};
use crate::schema::{IndexRecordOption, Term};
use crate::{DocId, DocSet, Score, TERMINATED};

pub struct PhraseWeight {
    phrase_terms: Vec<(usize, Term)>,
    similarity_weight_opt: Option<Bm25Weight>,
    slop: u32,
}

impl PhraseWeight {
    /// Creates a new phrase weight.
    /// If `similarity_weight_opt` is None, then scoring is disabled
    pub fn new(
        phrase_terms: Vec<(usize, Term)>,
        similarity_weight_opt: Option<Bm25Weight>,
    ) -> PhraseWeight {
        let slop = 0;
        PhraseWeight {
            phrase_terms,
            similarity_weight_opt,
            slop,
        }
    }

    fn fieldnorm_reader(&self, reader: &SegmentReader) -> crate::Result<FieldNormReader> {
        let field = self.phrase_terms[0].1.field();
        if self.similarity_weight_opt.is_some() {
            if let Some(fieldnorm_reader) = reader.fieldnorms_readers().get_field(field)? {
                return Ok(fieldnorm_reader);
            }
        }
        Ok(FieldNormReader::constant(reader.max_doc(), 1))
    }

    pub(crate) fn phrase_scorer(
        &self,
        reader: &SegmentReader,
        boost: Score,
    ) -> crate::Result<Option<PhraseScorer<SegmentPostings>>> {
        let Some((seek_result, mut scorer)) = self.phrase_scorer_danger(reader, 0, boost)? else {
            return Ok(None);
        };
        if let SeekDangerResult::SeekLowerBound(target) = seek_result {
            if target < TERMINATED {
                scorer.seek(target);
            }
        }
        Ok(Some(scorer))
    }

    fn phrase_scorer_danger(
        &self,
        reader: &SegmentReader,
        target: DocId,
        boost: Score,
    ) -> crate::Result<Option<(SeekDangerResult, PhraseScorer<SegmentPostings>)>> {
        let similarity_weight_opt = self
            .similarity_weight_opt
            .as_ref()
            .map(|similarity_weight| similarity_weight.boost_by(boost));
        let fieldnorm_reader = self.fieldnorm_reader(reader)?;
        let mut term_postings_list = Vec::new();
        for &(offset, ref term) in &self.phrase_terms {
            let Some(postings) = reader
                .inverted_index(term.field())?
                .read_postings(term, IndexRecordOption::WithFreqsAndPositions)?
            else {
                return Ok(None);
            };
            term_postings_list.push((offset, postings));
        }
        Ok(Some(PhraseScorer::new_danger(
            term_postings_list,
            similarity_weight_opt,
            fieldnorm_reader,
            self.slop,
            0,
            target,
        )))
    }

    pub fn slop(&mut self, slop: u32) {
        self.slop = slop;
    }
}

impl Weight for PhraseWeight {
    fn scorer(&self, reader: &SegmentReader, boost: Score) -> crate::Result<Box<dyn Scorer>> {
        if let Some(scorer) = self.phrase_scorer(reader, boost)? {
            Ok(Box::new(scorer))
        } else {
            Ok(Box::new(EmptyScorer))
        }
    }

    fn scorer_danger(
        &self,
        reader: &SegmentReader,
        target: DocId,
        boost: Score,
    ) -> crate::Result<(SeekDangerResult, Box<dyn Scorer>)> {
        let Some((seek_result, scorer)) = self.phrase_scorer_danger(reader, target, boost)? else {
            return Ok((
                SeekDangerResult::SeekLowerBound(TERMINATED),
                Box::new(EmptyScorer),
            ));
        };
        Ok((seek_result, Box::new(scorer)))
    }

    /// Skips stretches where no document can score above the threshold.
    ///
    /// An exact phrase occurs in a document at most as often as each of its
    /// terms, and every term's skip entries bound its frequencies per block
    /// of postings. Where the field has no norms the score depends only on
    /// that count, so over a stretch covered by one block of each term the
    /// least of those bounds bounds every score in it. Stretches that cannot
    /// beat the threshold are passed by reading skip entries alone; the
    /// phrase is matched only where a document might place. With every match
    /// scoring the same (a phrase that occurs once per document), once the
    /// collector holds its page the rest of the segment is passed this way.
    fn for_each_pruning(
        &self,
        threshold: Score,
        reader: &SegmentReader,
        callback: &mut dyn FnMut(DocId, Score) -> Score,
    ) -> crate::Result<()> {
        let Some(mut scorer) = self.phrase_scorer(reader, 1.0)? else {
            return Ok(());
        };
        let fieldnorm_reader = self.fieldnorm_reader(reader)?;
        let similarity = match &self.similarity_weight_opt {
            Some(similarity) if self.slop == 0 && fieldnorm_reader.is_constant() => similarity,
            _ => {
                for_each_pruning_scorer(&mut scorer, threshold, callback);
                return Ok(());
            }
        };
        let fieldnorm_id = fieldnorm_reader.fieldnorm_id(0);
        let mut blocks = Vec::with_capacity(self.phrase_terms.len());
        for (_, term) in &self.phrase_terms {
            match reader
                .inverted_index(term.field())?
                .read_block_postings(term, IndexRecordOption::WithFreqs)?
            {
                Some(postings) => blocks.push(postings),
                None => return Ok(()),
            }
        }
        // The stretch from `doc` covered by the current block of every term,
        // and whether no document in it can score above `threshold`.
        let mut stretch = |doc: DocId, threshold: Score| -> (DocId, bool) {
            let mut last = TERMINATED;
            let mut max_term_freq: Option<u32> = None;
            for postings in &mut blocks {
                postings.seek_block(doc);
                last = last.min(postings.skip_reader().last_doc_in_block());
                if let Some(term_freq) = postings.block_max_term_freq() {
                    max_term_freq = Some(max_term_freq.map_or(term_freq, |m| m.min(term_freq)));
                }
            }
            let below = last != TERMINATED
                && max_term_freq.is_some_and(|term_freq| {
                    similarity.max_score_with_term_freq(fieldnorm_id, term_freq) <= threshold
                });
            (last, below)
        };
        let mut threshold = threshold;
        let mut doc = scorer.doc();
        while doc != TERMINATED {
            let (mut last, below) = stretch(doc, threshold);
            if below {
                let mut target = last + 1;
                loop {
                    let (next_last, next_below) = stretch(target, threshold);
                    if !next_below {
                        break;
                    }
                    target = next_last + 1;
                }
                doc = scorer.seek(target);
                continue;
            }
            if last == TERMINATED {
                last = TERMINATED - 1;
            }
            while doc <= last {
                #[cfg(test)]
                pruning_tests::SCORED.with(|n| n.set(n.get() + 1));
                let score = scorer.score();
                if score > threshold {
                    threshold = callback(doc, score);
                }
                doc = scorer.advance();
            }
        }
        Ok(())
    }

    fn explain(&self, reader: &SegmentReader, doc: DocId) -> crate::Result<Explanation> {
        let scorer_opt = self.phrase_scorer(reader, 1.0)?;
        if scorer_opt.is_none() {
            return Err(does_not_match(doc));
        }
        let mut scorer = scorer_opt.unwrap();
        if scorer.seek(doc) != doc {
            return Err(does_not_match(doc));
        }
        let fieldnorm_reader = self.fieldnorm_reader(reader)?;
        let fieldnorm_id = fieldnorm_reader.fieldnorm_id(doc);
        let phrase_count = scorer.phrase_count();
        let mut explanation = Explanation::new("Phrase Scorer", scorer.score());
        if let Some(similarity_weight) = self.similarity_weight_opt.as_ref() {
            explanation.add_detail(similarity_weight.explain(fieldnorm_id, phrase_count));
        }
        Ok(explanation)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::create_index;
    use crate::docset::{SeekDangerResult, TERMINATED};
    use crate::query::{EnableScoring, PhraseQuery, Weight};
    use crate::{DocSet, Term};

    #[test]
    pub fn test_phrase_count() -> crate::Result<()> {
        let index = create_index(&["a c", "a a b d a b c", " a b"])?;
        let schema = index.schema();
        let text_field = schema.get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let phrase_query = PhraseQuery::new(vec![
            Term::from_field_text(text_field, "a"),
            Term::from_field_text(text_field, "b"),
        ]);
        let enable_scoring = EnableScoring::enabled_from_searcher(&searcher);
        let phrase_weight = phrase_query.phrase_weight(enable_scoring).unwrap();
        let mut phrase_scorer = phrase_weight
            .phrase_scorer(searcher.segment_reader(0u32), 1.0)?
            .unwrap();
        assert_eq!(phrase_scorer.doc(), 1);
        assert_eq!(phrase_scorer.phrase_count(), 2);
        assert_eq!(phrase_scorer.advance(), 2);
        assert_eq!(phrase_scorer.doc(), 2);
        assert_eq!(phrase_scorer.phrase_count(), 1);
        assert_eq!(phrase_scorer.advance(), TERMINATED);
        Ok(())
    }

    #[test]
    fn test_phrase_weight_scorer_danger() -> crate::Result<()> {
        let index = create_index(&["a b", "a c b", "a b", "a c"])?;
        let schema = index.schema();
        let text_field = schema.get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let phrase_query = PhraseQuery::new(vec![
            Term::from_field_text(text_field, "a"),
            Term::from_field_text(text_field, "b"),
        ]);
        let phrase_weight =
            phrase_query.phrase_weight(EnableScoring::disabled_from_searcher(&searcher))?;
        let reader = searcher.segment_reader(0);

        let (seek_result, mut scorer) = phrase_weight.scorer_danger(reader, 1, 1.0)?;
        assert_eq!(seek_result, SeekDangerResult::SeekLowerBound(2));
        assert_eq!(scorer.seek_danger(2), SeekDangerResult::Found);
        assert_eq!(scorer.doc(), 2);

        let (seek_result, scorer) = phrase_weight.scorer_danger(reader, 2, 1.0)?;
        assert_eq!(seek_result, SeekDangerResult::Found);
        assert_eq!(scorer.doc(), 2);

        let (seek_result, _) = phrase_weight.scorer_danger(reader, 3, 1.0)?;
        assert_eq!(seek_result, SeekDangerResult::SeekLowerBound(TERMINATED));

        let scoring_phrase_weight =
            phrase_query.phrase_weight(EnableScoring::enabled_from_searcher(&searcher))?;
        let (seek_result, mut danger_scorer) =
            scoring_phrase_weight.scorer_danger(reader, 2, 2.0)?;
        assert_eq!(seek_result, SeekDangerResult::Found);
        let mut regular_scorer = scoring_phrase_weight.scorer(reader, 2.0)?;
        assert_eq!(regular_scorer.seek(2), 2);
        assert_eq!(danger_scorer.score(), regular_scorer.score());
        Ok(())
    }
}

#[cfg(test)]
mod pruning_tests {
    use std::collections::BinaryHeap;

    thread_local! {
        /// Documents the phrase pruning path scored on this thread.
        pub(super) static SCORED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    use crate::query::{EnableScoring, PhraseQuery, Weight};
    use crate::schema::{
        IndexRecordOption, JsonObjectOptions, Schema, TextFieldIndexing, TextOptions,
    };
    use crate::{DocId, DocSet, Index, IndexWriter, Score, TERMINATED, Term};

    /// Top `limit` by score, ties to the lower doc, as a collector would
    /// keep them; also how many documents the weight handed over.
    fn top(
        weight: &dyn Weight,
        reader: &crate::SegmentReader,
        limit: usize,
    ) -> (Vec<DocId>, usize) {
        let mut heap: BinaryHeap<std::cmp::Reverse<(u32, std::cmp::Reverse<DocId>)>> =
            BinaryHeap::new();
        let mut seen = 0;
        weight
            .for_each_pruning(Score::MIN, reader, &mut |doc, score| {
                seen += 1;
                heap.push(std::cmp::Reverse((score.to_bits(), std::cmp::Reverse(doc))));
                if heap.len() > limit {
                    heap.pop();
                }
                if heap.len() == limit {
                    // Strictly above the worst held: ties go to the lower doc,
                    // which came first.
                    f32::from_bits(heap.peek().unwrap().0.0)
                } else {
                    Score::MIN
                }
            })
            .unwrap();
        let mut docs: Vec<_> = heap.into_iter().map(|r| (r.0.0, r.0.1.0)).collect();
        docs.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        (docs.into_iter().map(|d| d.1).collect(), seen)
    }

    fn brute(weight: &dyn Weight, reader: &crate::SegmentReader, limit: usize) -> Vec<DocId> {
        let mut scorer = weight.scorer(reader, 1.0).unwrap();
        let mut all = Vec::new();
        while scorer.doc() != TERMINATED {
            all.push((scorer.score().to_bits(), scorer.doc()));
            scorer.advance();
        }
        all.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        all.into_iter().take(limit).map(|d| d.1).collect()
    }

    fn check(json: bool) {
        let mut builder = Schema::builder();
        let indexing = TextFieldIndexing::default()
            .set_index_option(IndexRecordOption::WithFreqsAndPositions)
            .set_fieldnorms(false);
        let field = if json {
            builder.add_json_field(
                "j",
                JsonObjectOptions::default().set_indexing_options(indexing),
            )
        } else {
            builder.add_text_field("t", TextOptions::default().set_indexing_options(indexing))
        };
        let index = Index::create_in_ram(builder.build());
        let mut writer: IndexWriter = index.writer_for_tests().unwrap();
        for i in 0..20_000u32 {
            // Every third document holds the phrase once; a few, late and
            // scattered, hold it two or three times; the rest hold its words
            // apart.
            let text = if i % 3 == 0 {
                match i {
                    9_999 | 15_000 => "x place order y place order z place order".to_string(),
                    12_003 | 18_000 => "place order and place order".to_string(),
                    _ => format!("failed to place order {i}"),
                }
            } else {
                format!("order {i} place")
            };
            let mut doc = crate::TantivyDocument::default();
            if json {
                doc.add_object(
                    field,
                    [("body".to_string(), crate::schema::OwnedValue::Str(text))]
                        .into_iter()
                        .collect(),
                );
            } else {
                doc.add_text(field, text);
            }
            writer.add_document(doc).unwrap();
        }
        writer.commit().unwrap();
        let searcher = index.reader().unwrap().searcher();
        assert_eq!(searcher.segment_readers().len(), 1);
        let reader = searcher.segment_reader(0);
        let term = |w: &str| {
            if json {
                let mut t = Term::from_field_json_path(field, "body", false);
                t.append_type_and_str(w);
                t
            } else {
                Term::from_field_text(field, w)
            }
        };
        let query = PhraseQuery::new(vec![term("place"), term("order")]);
        let weight = query
            .phrase_weight(EnableScoring::enabled_from_searcher(&searcher))
            .unwrap();
        for limit in [1, 3, 4, 10, 100] {
            SCORED.with(|n| n.set(0));
            let (got, _) = top(&weight, reader, limit);
            assert_eq!(
                got,
                brute(&weight, reader, limit),
                "json={json} limit={limit}"
            );
            // Once the page is full, stretches of ties are passed from the
            // skip entries: the page, the stretches holding a repeated
            // phrase and the last (unbounded) block are scored, not all 6,667.
            let scored = SCORED.with(|n| n.get());
            assert!(
                scored > 0 && scored < limit + 1_000,
                "json={json} limit={limit}: scored {scored} of 6,667"
            );
        }
        let mut slop = PhraseQuery::new(vec![term("place"), term("order")]);
        slop.set_slop(1);
        let weight = slop
            .phrase_weight(EnableScoring::enabled_from_searcher(&searcher))
            .unwrap();
        assert_eq!(top(&weight, reader, 10).0, brute(&weight, reader, 10));
    }

    #[test]
    fn phrases_without_norms_pass_what_cannot_place() {
        check(false);
        check(true);
    }
}
