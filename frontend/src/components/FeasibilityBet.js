import React, { useState, useEffect, useCallback } from 'react';

const API = process.env.REACT_APP_API_URL || 'http://localhost:8000';

const MODES = [
  { id: 'dc',   label: 'Double Chance', hint: 'Win-or-draw bankers' },
  { id: '1x2',  label: 'Match Result',  hint: 'Straight favourites' },
  { id: 'safe', label: 'Safest',        hint: 'Incl. O/U & BTTS' },
];

const BAND = {
  strong:   { label: '🟢 Strong',   cls: 'text-emerald-400' },
  moderate: { label: '🟡 Moderate', cls: 'text-yellow-400' },
  longshot: { label: '🔴 Longshot', cls: 'text-red-400' },
};

export default function FeasibilityBet() {
  const [n, setN]         = useState(12);
  const [mode, setMode]   = useState('dc');
  const [data, setData]   = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const load = useCallback(() => {
    setLoading(true); setError(null);
    fetch(`${API}/api/v1/bets/feasibility?n=${n}&mode=${mode}`)
      .then(r => { if (!r.ok) throw new Error(r.statusText); return r.json(); })
      .then(setData)
      .catch(e => setError(e.message))
      .finally(() => setLoading(false));
  }, [n, mode]);

  useEffect(() => { load(); }, [load]);

  const f = data?.feasibility;
  const band = f ? (BAND[f.band] || { label: f.band, cls: 'text-gray-300' }) : null;

  return (
    <div>
      <div className="mb-5">
        <h2 className="text-xl font-bold text-white">Feasibility Bet</h2>
        <p className="text-sm text-gray-400 mt-1 max-w-2xl">
          A banker accumulator: the most-probable selections across the upcoming slate,
          combined into one bet. The headline is the <span className="text-emerald-400">combined
          probability</span> — how likely it is that <em>all</em> legs land.
        </p>
      </div>

      {/* Controls */}
      <div className="flex flex-wrap items-center gap-4 mb-5">
        <div className="flex gap-1">
          {MODES.map(m => (
            <button key={m.id} onClick={() => setMode(m.id)} title={m.hint}
              className={`px-3 py-1.5 rounded text-sm font-semibold transition-colors ${
                mode === m.id ? 'bg-green-500 text-white' : 'bg-gray-700 text-gray-300 hover:bg-gray-600'
              }`}>{m.label}</button>
          ))}
        </div>
        <label className="flex items-center gap-2 text-sm text-gray-400">
          Legs
          <input type="range" min="2" max="20" value={n}
            onChange={e => setN(Number(e.target.value))} className="accent-green-500" />
          <span className="tabular-nums text-white w-6">{n}</span>
        </label>
      </div>

      {loading && <div className="text-gray-400">Building accumulator…</div>}
      {error && <div className="text-red-400">Error: {error}</div>}

      {!loading && !error && f && (
        <>
          {/* Headline feasibility */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-5">
            <Stat label="Combined probability" value={`${f.combined_prob_pct.toFixed(1)}%`} big />
            <Stat label="Combined fair odds" value={`${f.combined_fair_odds}`} big />
            <Stat label="Avg leg" value={`${f.avg_leg_prob_pct}%`} />
            <Stat label="Rating" value={band.label} cls={band.cls} />
          </div>

          {/* Legs */}
          <div className="overflow-x-auto rounded-lg border border-gray-700">
            <table className="w-full text-sm">
              <thead className="bg-gray-800 text-gray-400 text-xs uppercase tracking-wide">
                <tr>
                  <th className="text-left px-3 py-2 w-8">#</th>
                  <th className="text-left px-3 py-2">Match</th>
                  <th className="text-left px-3 py-2">Selection</th>
                  <th className="text-right px-3 py-2">Prob</th>
                  <th className="text-right px-3 py-2">Fair odds</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-700">
                {(data.legs || []).map((leg, i) => (
                  <tr key={i} className="bg-gray-900 hover:bg-gray-800/60">
                    <td className="px-3 py-2 text-gray-500 tabular-nums">{i + 1}</td>
                    <td className="px-3 py-2">
                      <span className="text-[10px] text-gray-500 mr-1">{leg.competition}</span>
                      <span className="text-white">{leg.match}</span>
                      <div className="text-[10px] text-gray-600">{leg.match_date}</div>
                    </td>
                    <td className="px-3 py-2 text-emerald-300">{leg.selection}</td>
                    <td className="px-3 py-2 text-right tabular-nums text-gray-200">{leg.prob_pct}%</td>
                    <td className="px-3 py-2 text-right tabular-nums text-gray-400">{leg.fair_odds}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-gray-500 mt-3">
            All {data.n} legs must land. One selection per match, so the combined
            probability is the product of the leg probabilities.
          </p>
        </>
      )}

      {!loading && !error && !f && (
        <div className="bg-gray-800 border border-gray-700 rounded-lg p-6 text-gray-400">
          {data?.note || 'No selections available right now.'}
        </div>
      )}
    </div>
  );
}

function Stat({ label, value, big, cls }) {
  return (
    <div className="bg-gray-800 border border-gray-700 rounded-lg px-4 py-3">
      <div className={`font-bold ${big ? 'text-2xl' : 'text-lg'} ${cls || 'text-white'}`}>{value}</div>
      <div className="text-xs text-gray-400 mt-0.5">{label}</div>
    </div>
  );
}
