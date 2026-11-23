import { useEffect, useMemo, useRef, useState } from "react";
import {
  ReactFlow, Background, Controls, Handle, Position, MarkerType,
  type Node, type Edge, type NodeProps, type ReactFlowInstance,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type { HopSummary, SeedDetail } from "../api";
import { COLOUR_BY_LABEL, hopValue, pct, ramp, type ColourBy } from "../colour";

type HopData = { hop: HopSummary; colour: string; dim: boolean; selected: boolean };
type RootData = { text: string; words: number; dim: boolean };
type LaneData = { text: string };

function HopNode({ data }: NodeProps<Node<HopData>>) {
  const h = data.hop;
  const who = h.author === "human" ? "Team member" : h.model;
  return (
    <div className={`node${data.dim ? " dim" : ""}${data.selected ? " selected" : ""}`}
      style={{ ["--c" as string]: data.colour }}
      title={`${h.row_id}: click to inspect`}>
      <Handle type="target" position={Position.Left} />
      <div className="h"><span>Hop {h.hop}</span><span className="who">{who}</span></div>
      <div className="k"><span>Wording kept</span><b>{pct(h.root_similarity)}</b></div>
      <div className="k"><span>Numbers kept</span><b>{pct(h.number_retention)}</b></div>
      <div className="k"><span>Words</span><b>{h.child_words}</b></div>
      <Handle type="source" position={Position.Right} />
    </div>
  );
}

function RootNode({ data }: NodeProps<Node<RootData>>) {
  return (
    <div className={`node root${data.dim ? " dim" : ""}`}>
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

const X0 = 260, DX = 215, LANE_Y = { A: 0, B: 250 } as const;
const LANE_NAME = { A: "Chain A: a team member retells it first, then AI", B: "Chain B: AI from the start" };

export default function ChainGraph({ detail, selected, onSelect }: {
  detail: SeedDetail;
  selected: string | null;
  onSelect: (rowId: string) => void;
}) {
  const [colourBy, setColourBy] = useState<ColourBy>("root_similarity");
  const [step, setStep] = useState(5);
  const [playing, setPlaying] = useState(false);
  const timer = useRef<number | null>(null);
  const box = useRef<HTMLDivElement | null>(null);
  const flow = useRef<ReactFlowInstance | null>(null);

  // keep the whole chain in view when the panel beside it opens or the window resizes
  useEffect(() => {
    if (!box.current) return;
    const ro = new ResizeObserver(() => flow.current?.fitView({ padding: 0.12 }));
    ro.observe(box.current);
    return () => ro.disconnect();
  }, []);

  // restart view when the seed changes
  useEffect(() => { setStep(5); setPlaying(false); }, [detail.source.seed_id]);

  useEffect(() => {
    if (!playing) return;
    timer.current = window.setInterval(() => {
      setStep((s) => {
        if (s >= 5) { setPlaying(false); return 5; }
        return s + 1;
      });
    }, 1100);
    return () => { if (timer.current) window.clearInterval(timer.current); };
  }, [playing]);

  const play = () => { setStep(0); setPlaying(true); };

  const { nodes, edges } = useMemo(() => {
    const nodes: Node[] = [{
      id: "root", type: "root", position: { x: 0, y: 105 },
      data: { text: detail.source.root_text, words: detail.source.root_text.split(/\s+/).length, dim: false },
    }];
    const edges: Edge[] = [];
    (["A", "B"] as const).forEach((lane) => {
      const hops = detail.chains[lane] ?? [];
      nodes.push({
        id: `lane-${lane}`, type: "lane", position: { x: X0, y: LANE_Y[lane] - 34 },
        data: { text: LANE_NAME[lane] }, selectable: false, draggable: false,
      });
      let prev = "root";
      hops.forEach((h) => {
        nodes.push({
          id: h.row_id, type: "hop", position: { x: X0 + (h.hop - 1) * DX, y: LANE_Y[lane] },
          data: { hop: h, colour: ramp(hopValue(h, colourBy)), dim: h.hop > step, selected: h.row_id === selected },
        });
        const live = h.hop <= step;
        const travelling = playing && h.hop === step;
        edges.push({
          id: `${prev}->${h.row_id}`, source: prev, target: h.row_id,
          animated: travelling,
          style: { stroke: live ? "#4a5866" : "#dde3e8", strokeWidth: travelling ? 2.5 : 1.5 },
          markerEnd: { type: MarkerType.ArrowClosed, color: live ? "#4a5866" : "#dde3e8" },
        });
        prev = h.row_id;
      });
    });
    return { nodes, edges };
  }, [detail, colourBy, step, playing, selected]);

  return (
    <div className="graph-wrap">
      <div className="graph-tools">
        <button className="play" onClick={play} disabled={playing}>
          {playing ? `Passing on… hop ${step}` : "Play the chain"}
        </button>
        <label>
          Colour hops by
          <select value={colourBy} onChange={(e) => setColourBy(e.target.value as ColourBy)}>
            {Object.entries(COLOUR_BY_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </label>
        <div className="legend" aria-hidden>
          <span>drifted</span><span className="ramp" /><span>faithful</span>
        </div>
      </div>
      <div className="graph" ref={box}>
        <ReactFlow
          nodes={nodes} edges={edges} nodeTypes={nodeTypes}
          fitView fitViewOptions={{ padding: 0.12 }}
          onInit={(inst) => { flow.current = inst as unknown as ReactFlowInstance; }}
          nodesDraggable={false} nodesConnectable={false} elementsSelectable
          onNodeClick={(_, n) => { if (n.type === "hop") onSelect(n.id); }}
          proOptions={{ hideAttribution: true }}
          minZoom={0.3}
        >
          <Background gap={24} color="#e8edf1" />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
    </div>
  );
}
