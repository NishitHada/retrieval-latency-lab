Turning on fuzzy search fixed typos in my benchmark. It also broke searches that had none.

Fuzzy matching lets a keyword search accept words that are a letter or two away. In Elasticsearch it's one setting, and it's tempting to switch it on everywhere. So I measured what it helps and what it costs.

I took 648 financial questions, added one typo to each, and also ran 300 exact codes that each appear in one document.

First surprise: embeddings weren't typo-proof. One typo per question cost (nDCG@10):
→ Vector search: 0.060 (0.393 to 0.334)
→ Keyword search: 0.038 (0.248 to 0.210)
→ Keyword search with fuzzy matching: 0.002, within noise

So fuzziness did its job on typos. It also rescued mistyped codes. Right document in the top 10:
→ Fuzzy off: 7%
→ Fuzzy on: 44%

Then the bill arrived, on searches that were typed correctly:
→ Exact code on its own: 81% down to 59%
→ Exact code inside a question: 68% down to 34%
→ Normal questions: 0.248 down to 0.195

Why? A near miss counts as a match. Search for form 1099-S and the top result is about 1099-B. Search for 40MPG and you get 30mpg. For a person that's a typo. For a code, it's a different thing.

It was slower too: median keyword search went from 4.8 to 9.0 ms on finance, and from 4.6 to 15.5 ms on science.

The science dataset was gentler: normal questions didn't change beyond noise, but bare codes still fell from 97% to 88%.

And hybrid? With a light keyword vote, tuned on questions, it barely noticed either way. With equal votes, it inherited both the gains and the damage.

What I'd do:
• Keep fuzziness off by default.
• Search exactly first. Fall back to fuzzy only when the exact search finds little or nothing.
• Never let a fuzzy match outrank an exact one for codes, IDs and part numbers.

The fallback is my reading of the results. I haven't benchmarked it yet.

Caveats: artificial typos, one per query, two public datasets, small embedding model for the numbers above.

Part 3 of 9. Next: where the time actually goes in a RAG pipeline.

Is fuzzy matching on in your search? Do you know what it does to your product codes?

Full results: https://github.com/NishitHada/retrieval-latency-lab/blob/main/results/FUZZY.md
Code: https://github.com/NishitHada/retrieval-latency-lab

#Search #Elasticsearch #RAG #AIEngineering #SystemDesign
