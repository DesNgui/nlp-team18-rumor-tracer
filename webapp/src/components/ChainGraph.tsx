import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  ReactFlow, Background, Controls, Handle, Position, MarkerType,
  type Node, type Edge, type NodeProps, type ReactFlowInstance,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type { HopSummary, Lane, SeedDetail } from "../api";
import { COLOUR_BY_LABEL, STATUS, STATUS_ORDER, V7_RAMP_CSS, hopColour, pct, type ColourBy } from "../colour";

type HopData = { hop: HopSummary; colour: string; dim: boolean; selected: boolean };
type RootData = { text: string; words: number; selected: boolean };
type LaneData = { text: string };

function HopNode({ data }: NodeProps<Node<HopData>>) {
  const h = data.hop;
  const who = h.author === "human" ? "Team member" : h.model;
  const st = h.change?.overall;
  return (
    <div className={`node${data.dim ? " dim" : ""}${data.selected ? " selected" : ""}`}
      style={{ ["--c" as string]: data.colour }}>
      <Handle type="target" position={Position.Left} />
      <div className="h"><span className="hop-name"><i className="dot" aria-hidden />Hop {h.hop}</span><span className="who">{who}</span></div>
      {h.corrected && <div className="corr-tag" title="A flag on this hop was corrected in the annotation review">Corrected</div>}
      <div className="k"><span>Wording kept</span><b>{pct(h.root_similarity)}</b></div>
      <div className="k"><span>Numbers kept</span><b>{pct(h.number_retention)}</b></div>
      <div className="k"><span>Words</span><b>{h.child_words}</b></div>
      {st && <span className={`status-chip ${st}`} title={STATUS[st].tip}>{STATUS[st].label}</span>}
      <Handle type="source" position={Position.Right} />
    </div>
  );
}

function RootNode({ data }: NodeProps<Node<RootData>>) {
  return (
    <div className={`node root${data.selected ? " selected" : ""}`}>
      <div className="h"><span>Original</span><span className="who">{data.words} words</span></div>
      <div className="snip">{data.text}</div>
      <Handle type="source" position={Position.Right} />
    </div>
  );
}

function LaneNode({ data }: NodeProps<Node<LaneData>>) {
  return <div className="lane-label">{data.text}</div>;
}

const nodeTypes = { hop: HopNode, root: RootNode, lane: LaneNode };

const X0 = 268, DX = 216, LANE_DY = 268;
const LANE_NAME: Record<Lane, string> = { A: "Chain A · team member first", B: "Chain B · AI only", U: "Your chain" };
const EDGE_LIVE = "#4b535b", EDGE_IDLE = "#d6d5d0";

export default function ChainGraph({ detail, selected, onSelect, lead, footer, colourOptions }: {
  detail: SeedDetail;
  selected: string | null;
  onSelect: (rowId: string) => void;
  lead: ReactNode;
  footer?: ReactNode;
  colourOptions?: ColourBy[];
}) {
  const options = colourOptions ?? (Object.keys(COLOUR_BY_LABEL) as ColourBy[]);
  const [colourBy, setColourBy] = useState<ColourBy>(options[0]);
  const lanes = (["A", "B", "U"] as Lane[]).filter((l) => detail.chains[l]?.length);
  const maxHop = Math.max(1, ...lanes.map((l) => detail.chains[l]!.length));
  const [step, setStep] = useState(maxHop);
  const [playing, setPlaying] = useState(false);
  const timer = useRef<number | null>(null);
  const box = useRef<HTMLDivElement | null>(null);
  const flow = useRef<ReactFlowInstance | null>(null);

  // keep the whole chain in view when the window resizes
  useEffect(() => {
    if (!box.current) return;
    const ro = new ResizeObserver(() => flow.current?.fitView({ padding: 0.1 }));
    ro.observe(box.current);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    if (!playing) return;
    timer.current = window.setInterval(() => {
      setStep((s) => {
        if (s >= maxHop) { setPlaying(false); return maxHop; }
        return s + 1;
      });
    }, 1100);
    return () => { if (timer.current) window.clearInterval(timer.current); };
  }, [playing, maxHop]);

  const play = () => { setStep(0); setPlaying(true); };

  const { nodes, edges } = useMemo(() => {
    const mid = ((lanes.length - 1) * LANE_DY) / 2;
    const nodes: Node[] = [{
      id: "root", type: "root", position: { x: 0, y: mid + 20 },
      data: { text: detail.source.root_text, words: detail.source.root_text.split(/\s+/).length, selected: selected === "root" },
    }];
    const edges: Edge[] = [];
    lanes.forEach((lane, li) => {
      const hops = detail.chains[lane] ?? [];
      const y = li * LANE_DY;
      nodes.push({
        id: `lane-${lane}`, type: "lane", position: { x: X0, y: y - 34 },
        data: { text: LANE_NAME[lane] }, selectable: false, draggable: false,
      });
      let prev = "root";
      hops.forEach((h) => {
        nodes.push({
          id: h.row_id, type: "hop", position: { x: X0 + (h.hop - 1) * DX, y },
          data: { hop: h, colour: hopColour(h, colourBy), dim: h.hop > step, selected: h.row_id === selected },
        });
        const live = h.hop <= step;
        const travelling = playing && h.hop === step;
        edges.push({
          id: `${prev}->${h.row_id}`, source: prev, target: h.row_id,
          animated: travelling,
          style: { stroke: live ? EDGE_LIVE : EDGE_IDLE, strokeWidth: travelling ? 2.5 : 1.5 },
          markerEnd: { type: MarkerType.ArrowClosed, color: live ? EDGE_LIVE : EDGE_IDLE },
        });
        prev = h.row_id;
      });
    });
    return { nodes, edges };
  }, [detail, colourBy, step, playing, selected, lanes.join()]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="stage-inner">
      <div className="stage-bar">
        {lead}
        <div className="stage-tools">
          {options.length > 1 && <>
            <label className="sr-only" htmlFor="colour-by">Colour hops by</label>
            <select id="colour-by" className="input" value={colourBy} onChange={(e) => setColourBy(e.target.value as ColourBy)}>
              {options.map((k) => <option key={k} value={k}>{COLOUR_BY_LABEL[k]}</option>)}
            </select>
          </>}
          <button className="btn btn--primary" onClick={play} disabled={playing}>
            <svg viewBox="0 0 14 14" aria-hidden><path d="M3 1.8v10.4L12 7z" fill="currentColor" /></svg>
            {playing ? <span className="num">Hop {step}</span> : "Play chain"}
          </button>
        </div>
      </div>
      <div className="graph" ref={box}>
        <ReactFlow
          nodes={nodes} edges={edges} nodeTypes={nodeTypes}
          fitView fitViewOptions={{ padding: 0.1 }}
          onInit={(inst) => { flow.current = inst as unknown as ReactFlowInstance; }}
          nodesDraggable={false} nodesConnectable={false} elementsSelectable
          onNodeClick={(_, n) => { if (n.type === "hop" || n.type === "root") onSelect(n.id); }}
          proOptions={{ hideAttribution: true }}
          minZoom={0.3}
        >
          <Background gap={24} color="rgba(29, 35, 41, .08)" />
          <Controls showInteractive={false} position="bottom-left" />
        </ReactFlow>
        {colourBy === "v7" ? (
          <div className="legend" aria-hidden>
            <span>Reviewed last</span><span className="ramp" style={{ background: V7_RAMP_CSS }} /><span>First</span>
            <span className="legend-item"><i style={{ background: "#d6d5d0" }} />Train set, not scored</span>
          </div>
        ) : colourBy === "change" ? (
          <div className="legend" aria-hidden>
            {STATUS_ORDER.map((s) => <span key={s} className="legend-item"><i style={{ background: STATUS[s].colour }} />{STATUS[s].label}</span>)}
          </div>
        ) : (
          <div className="legend" aria-hidden>
            <span>Drifted</span><span className="ramp" /><span>Faithful</span>
          </div>
        )}
      </div>
      {footer}
    </div>
  );
}
