/**
 * Persistent application shell with sidebar navigation and main content outlet.
 * Renders GraphMind branding and `NavLink` items for all primary routes. Exists
 * to keep navigation consistent across pages without duplicating layout markup.
 */
import { NavLink, Outlet } from 'react-router-dom'
import {
  FileText,
  LayoutDashboard,
  MessageSquare,
  Network,
} from 'lucide-react'

const navItems = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/documents', label: 'Documents', icon: FileText },
  { to: '/graph', label: 'Graph Explorer', icon: Network },
  { to: '/chat', label: 'Ask GraphMind', icon: MessageSquare },
]

export function AppLayout() {
  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex">
      <aside className="w-60 shrink-0 border-r border-slate-800 bg-slate-900/60 flex flex-col">
        <div className="p-5 border-b border-slate-800">
          <div className="flex items-center gap-2.5">
            <div className="h-8 w-8 rounded-lg bg-indigo-500/20 border border-indigo-400/30 flex items-center justify-center text-indigo-300">
              <Network className="h-4 w-4" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-white leading-none">
                GraphMind
              </h1>
              <span className="text-[11px] text-slate-400">
                Knowledge Graph AI
              </span>
            </div>
          </div>
        </div>

        <nav className="p-3 space-y-1 flex-1">
          {navItems.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                `flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                  isActive
                    ? 'bg-indigo-500/15 text-indigo-300 border border-indigo-500/30'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                }`
              }
            >
              <Icon className="h-4 w-4" />
              {label}
            </NavLink>
          ))}
        </nav>
      </aside>

      <main className="flex-1 min-w-0 flex flex-col">
        <Outlet />
      </main>
    </div>
  )
}
