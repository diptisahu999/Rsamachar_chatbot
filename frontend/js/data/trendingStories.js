/**
 * Seeded RSamachar editorial briefs for initial UI rendering and quick prompts.
 */
export const TRENDING_STORIES = [
  {
    id: "national-brief",
    tabLabel: "National",
    title: "Parliament Session & Policy Updates",
    category: "NATIONAL",
    sourceTier: "API + RAG",
    summary: "Track live committee updates, legislative schedules, and past RSamachar coverage.",
    imageUrl: "",
    prompts: [
      "Summarize today's national bulletins",
      "What did RSamachar archive report last week?",
    ],
  },
  {
    id: "economy-brief",
    tabLabel: "Economy",
    title: "Markets, RBI & Infrastructure Brief",
    category: "ECONOMY",
    sourceTier: "API + WEB",
    summary: "Combine internal editorial notes with public market releases and source citations.",
    imageUrl: "",
    prompts: [
      "Compare latest RBI commentary with prior editorials",
      "Any breaking infrastructure tenders today?",
    ],
  },
  {
    id: "regional-brief",
    tabLabel: "Regional",
    title: "State Desk & Civic Bulletins",
    category: "REGIONAL",
    sourceTier: "DB + API",
    summary: "Query structured desk records and verified regional dispatches.",
    imageUrl: "",
    prompts: [
      "List verified regional dispatches from the last 24 hours",
      "Check pending fact-check notes for state stories",
    ],
  },
];
