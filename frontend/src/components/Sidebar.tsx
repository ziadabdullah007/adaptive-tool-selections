import {Activity, BrainCircuit} from 'lucide-react'
export function Sidebar({apiOnline}:{apiOnline:boolean}){
 return <aside className="sidebar">
  <div className="brand"><div className="brand-mark"><BrainCircuit size={22}/></div><div><b>ADAPTIVE</b><span>TOOL SELECTION</span></div></div>
  <div className="side-label">WORKSPACE</div>
  <a className="nav-item active" href="#playground"><Activity size={17}/> Agent Playground</a>
  <div className="sidebar-bottom"><div className="system-card"><span className={`live-dot ${apiOnline?'':'offline'}`}></span><div><b>Backend API</b><small>{apiOnline?'Connected':'Offline'}</small></div></div><p>Three-agent research prototype · Offline-trained RL policies</p></div>
 </aside>
}
