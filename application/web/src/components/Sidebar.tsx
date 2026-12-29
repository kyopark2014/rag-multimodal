import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { api } from "../api";
import { formatBrandTitle } from "../formatBrandTitle";
import { BrandTitle } from "./BrandTitle";
import { useTheme } from "../hooks/useTheme";
import type { Theme } from "../theme";
import type { AppConfig, Task } from "../types";
import { ConfigDrawer } from "./ConfigDrawer";
import { TaskListItem } from "./TaskListItem";
import {
  AppearanceIcon,
  ChevronIcon,
  DashboardIcon,
  GuardrailIcon,
  LogoutIcon,
  McpIcon,
  MemoryIcon,
  ModelIcon,
  NewTaskIcon,
  SettingsIcon,
  SkillIcon,
  CloseIcon,
  SearchIcon,
  SidebarToggleIcon,} from "./SidebarIcons";

type DrawerKind = "skill" | "mcp" | "model" | "appearance" | null;

const THEME_OPTIONS = ["Light", "Dark"] as const;

function themeToLabel(theme: Theme): string {
  return theme === "light" ? "Light" : "Dark";
}

function labelToTheme(label: string): Theme {
  return label === "Light" ? "light" : "dark";
}

interface Props {
  userId: string;
  tasks: Task[];
  activeTask: Task | null;
  config: AppConfig | null;
  drawer: DrawerKind;
  open: boolean;
  onClose: () => void;
  onNewTask: () => void;
  onSelectTask: (id: string) => void;
  onOpenDrawer: (kind: DrawerKind) => void;
  onCloseDrawer: () => void;
  onPatchTask: (taskId: string, patch: Partial<Task>) => void | Promise<void>;
  onDeleteTask: (taskId: string) => void;
  onLogout: () => void;
  onOpenDashboard?: () => void;
  sidebarResizing?: boolean;
  onSidebarResizeStart?: (e: ReactPointerEvent<HTMLDivElement>) => void;
  onSidebarResizeReset?: () => void;
  onCollapse?: () => void;
}

export function Sidebar({
  userId,
  tasks,
  activeTask,
  config,
  drawer,
  open,
  onClose,
  onNewTask,
  onSelectTask,
  onOpenDrawer,
  onCloseDrawer,
  onPatchTask,
  onDeleteTask,
  onLogout,
  onOpenDashboard,
  sidebarResizing = false,
  onSidebarResizeStart,
  onSidebarResizeReset,
  onCollapse,
}: Props) {
  const skillBtnRef = useRef<HTMLButtonElement>(null);
  const mcpBtnRef = useRef<HTMLButtonElement>(null);
  const modelBtnRef = useRef<HTMLButtonElement>(null);
  const appearanceBtnRef = useRef<HTMLButtonElement>(null);
  const settingsSectionRef = useRef<HTMLDivElement>(null);
  const [settingsExpanded, setSettingsExpanded] = useState(false);
  const [settingsMenuMaxHeight, setSettingsMenuMaxHeight] = useState<number | undefined>();
  const { theme, setTheme } = useTheme();
  const skills = activeTask?.skills ?? config?.default_skills ?? [];
  const mcpServers = activeTask?.mcp_servers ?? config?.default_mcp_servers ?? [];
  const modelName = activeTask?.model_name ?? config?.default_model ?? "";
  const projectTitle = formatBrandTitle(config?.projectName ?? "agent");
  const brandMenuRef = useRef<HTMLDivElement>(null);
  const [brandMenuOpen, setBrandMenuOpen] = useState(false);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const searchRequestRef = useRef(0);
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<Task[] | null>(null);
  const [searchBusy, setSearchBusy] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const trimmedSearchQuery = searchQuery.trim();
  const searchActive = searchOpen && trimmedSearchQuery.length > 0;
  const visibleTasks = searchActive ? (searchResults ?? []) : tasks;
  const pinnedTasks = visibleTasks.filter((task) => task.pinned);
  const regularTasks = visibleTasks.filter((task) => !task.pinned);
  const modelOptions = config?.models ?? [];

  function collapseSettings() {
    setBrandMenuOpen(false);
    setSettingsExpanded(false);
    onCloseDrawer();
  }


  useLayoutEffect(() => {
    if (!settingsExpanded) {
      setSettingsMenuMaxHeight(undefined);
      return;
    }

    function updateSettingsMenuMaxHeight() {
      const section = settingsSectionRef.current;
      if (!section) return;
      const top = section.getBoundingClientRect().top;
      setSettingsMenuMaxHeight(Math.max(160, Math.floor(top - 16)));
    }

    updateSettingsMenuMaxHeight();
    window.addEventListener("resize", updateSettingsMenuMaxHeight);
    return () => window.removeEventListener("resize", updateSettingsMenuMaxHeight);
  }, [settingsExpanded]);

  useEffect(() => {
    if (!settingsExpanded) return;

    function onPointerDown(e: MouseEvent) {
      const target = e.target;
      if (!(target instanceof Element)) return;
      if (settingsSectionRef.current?.contains(target)) return;
      if (target.closest(".config-popover")) return;
      if (target.closest(".modal-overlay, .knowledge-graph-modal")) return;
      collapseSettings();
    }

    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") collapseSettings();
    }

    document.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [settingsExpanded, onCloseDrawer]);


  function closeSearch() {
    searchRequestRef.current += 1;
    setSearchOpen(false);
    setSearchQuery("");
    setSearchResults(null);
    setSearchBusy(false);
    setSearchError(null);
  }

  function toggleSearch() {
    if (searchOpen) {
      closeSearch();
      return;
    }
    collapseSettings();
    setBrandMenuOpen(false);
    setSearchOpen(true);
  }

  useEffect(() => {
    if (!searchOpen) return;
    searchInputRef.current?.focus();
  }, [searchOpen]);

  useEffect(() => {
    if (!searchOpen) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key !== "Escape") return;
      e.preventDefault();
      e.stopPropagation();
      closeSearch();
    }
    document.addEventListener("keydown", onKeyDown, true);
    return () => document.removeEventListener("keydown", onKeyDown, true);
  }, [searchOpen]);

  useEffect(() => {
    if (!searchActive) {
      setSearchResults(null);
      setSearchBusy(false);
      setSearchError(null);
      return;
    }
    const localMatches = tasks.filter((task) =>
      (task.title || "").toLocaleLowerCase().includes(trimmedSearchQuery.toLocaleLowerCase()),
    );
    setSearchResults(localMatches);
    setSearchBusy(true);
    setSearchError(null);
    const requestId = ++searchRequestRef.current;
    const timer = window.setTimeout(() => {
      void api
        .searchTasks(trimmedSearchQuery)
        .then((data) => {
          if (searchRequestRef.current !== requestId) return;
          setSearchResults(data.tasks ?? []);
        })
        .catch((err) => {
          if (searchRequestRef.current !== requestId) return;
          setSearchError(err instanceof Error ? err.message : "검색에 실패했습니다.");
        })
        .finally(() => {
          if (searchRequestRef.current !== requestId) return;
          setSearchBusy(false);
        });
    }, 220);
    return () => window.clearTimeout(timer);
  }, [searchActive, trimmedSearchQuery, tasks]);

  function renderTask(task: Task, hidePinBadge = false) {
    return (
      <TaskListItem
        key={task.id}
        task={task}
        active={activeTask?.id === task.id}
        hidePinBadge={hidePinBadge}
        snippet={searchActive ? task.snippet : null}
        onSelect={() => {
          collapseSettings();
          closeSearch();
          onSelectTask(task.id);
        }}
        onDelete={() => onDeleteTask(task.id)}
        onRename={(title) => onPatchTask(task.id, { title })}
        onTogglePin={() => onPatchTask(task.id, { pinned: !task.pinned })}
      />
    );
  }

  function toggleDrawer(kind: Exclude<DrawerKind, null>) {
    onOpenDrawer(drawer === kind ? null : kind);
  }

  function handleSettingApplied() {
    collapseSettings();
  }

  function handleDrawerClose() {
    onCloseDrawer();
  }


  function toggleBrandMenu() {
    if (brandMenuOpen) {
      setBrandMenuOpen(false);
      return;
    }
    collapseSettings();
    closeSearch();
    setBrandMenuOpen(true);
  }

  useEffect(() => {
    if (!brandMenuOpen) return;

    function onPointerDown(e: MouseEvent) {
      const target = e.target;
      if (!(target instanceof Element)) return;
      if (brandMenuRef.current?.contains(target)) return;
      setBrandMenuOpen(false);
    }

    function onKeyDown(e: KeyboardEvent) {
      if (e.key !== "Escape") return;
      e.preventDefault();
      e.stopPropagation();
      setBrandMenuOpen(false);
    }

    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown, true);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown, true);
    };
  }, [brandMenuOpen]);

  return (
    <>
      <aside className={`sidebar${open ? " sidebar-panel-open" : ""}`}>
        <div className="sidebar-header">
          <div className="brand-row">
            <div className="brand-menu-wrap" ref={brandMenuRef}>
              <button
                type="button"
                className={`brand brand-menu-btn${brandMenuOpen ? " is-open" : ""}`}
                title={projectTitle}
                aria-label={`${projectTitle} 메뉴`}
                aria-haspopup="menu"
                aria-expanded={brandMenuOpen}
                onClick={toggleBrandMenu}
              >
                <span className="brand-menu-label">
                  <BrandTitle title={projectTitle} />
                </span>
                <ChevronIcon className="brand-menu-chevron" />
              </button>
              {brandMenuOpen && (
                <div className="brand-menu" role="menu" aria-label={`${projectTitle} 메뉴`}>
                  <div className="brand-menu-user" title={userId}>
                    {userId}
                  </div>
                </div>
              )}
            </div>
            <div className="sidebar-header-actions">
              <button
                type="button"
                className="sidebar-close-btn"
                aria-label="메뉴 닫기"
                onClick={onClose}
              >
                <CloseIcon className="sidebar-icon" />
              </button>
              {onCollapse && (
                <button
                  type="button"
                  className="brand-collapse-btn"
                  aria-label="사이드바 숨기기"
                  title="사이드바 숨기기"
                  onClick={() => {
                    collapseSettings();
                    onCollapse();
                  }}
                >
                  <SidebarToggleIcon className="sidebar-icon" />
                </button>
              )}
              <button
                type="button"
                className={`brand-search-btn${searchOpen ? " is-active" : ""}`}
                aria-label="이전 task 검색"
                aria-pressed={searchOpen}
                title="검색"
                onClick={toggleSearch}
              >
                <SearchIcon className="sidebar-icon" />
              </button>
              <button
                type="button"
                className="brand-logout-btn"
                aria-label="나가기"
                title="나가기"
                onClick={onLogout}
              >
                <LogoutIcon className="sidebar-icon" />
              </button>
            </div>
          </div>
          {searchOpen && (
            <div className="task-search">
              <SearchIcon className="task-search-icon" />
              <input
                ref={searchInputRef}
                type="search"
                className="task-search-input"
                value={searchQuery}
                placeholder="이전 task 검색"
                aria-label="이전 task 검색"
                autoComplete="off"
                onChange={(e) => setSearchQuery(e.target.value)}
              />
              {searchQuery && (
                <button
                  type="button"
                  className="task-search-clear"
                  aria-label="검색어 지우기"
                  onClick={() => {
                    setSearchQuery("");
                    searchInputRef.current?.focus();
                  }}
                >
                  <CloseIcon className="sidebar-icon" />
                </button>
              )}
            </div>
          )}
        </div>

        <button
          type="button"
          className="sidebar-menu-btn"
          onClick={() => {
            collapseSettings();
            onNewTask();
          }}
        >
          <NewTaskIcon className="sidebar-icon" />
          <span>New task</span>
        </button>

        {config?.is_admin && onOpenDashboard && (
          <button
            type="button"
            className="sidebar-menu-btn"
            onClick={() => {
              collapseSettings();
              onOpenDashboard();
            }}
          >
            <DashboardIcon className="sidebar-icon" />
            <span>Dashboard</span>
          </button>
        )}

        <div className="task-list">
          {searchActive && searchError && (
            <div className="task-search-status is-error">{searchError}</div>
          )}
          {searchActive && !searchError && searchBusy && visibleTasks.length === 0 && (
            <div className="task-search-status">검색 중…</div>
          )}
          {searchActive &&
            !searchError &&
            !searchBusy &&
            visibleTasks.length === 0 && (
              <div className="task-search-status">검색 결과가 없습니다</div>
            )}
          {pinnedTasks.length > 0 && (
            <div className="task-list-section">
              <div className="section-label">{searchActive ? "검색 결과" : "Pinned"}</div>
              {pinnedTasks.map((task) => renderTask(task, true))}
            </div>
          )}
          {regularTasks.length > 0 && (
            <div className="task-list-section">
              {searchActive && pinnedTasks.length === 0 && (
                <div className="section-label">검색 결과</div>
              )}
              {!searchActive && pinnedTasks.length > 0 && (
                <div className="section-label">Tasks</div>
              )}
              {regularTasks.map((task) => renderTask(task))}
            </div>
          )}
        </div>

        <button
          ref={modelBtnRef}
          type="button"
          className={`sidebar-menu-btn${drawer === "model" ? " is-active" : ""}`}
          aria-expanded={drawer === "model"}
          aria-haspopup="dialog"
          title={modelName || "Model"}
          disabled={!activeTask}
          onClick={() => {
            setSettingsExpanded(false);
                    if (drawer === "model") {
              onCloseDrawer();
            } else {
              onOpenDrawer("model");
            }
          }}
        >
          <ModelIcon className="sidebar-icon" />
          <span>{modelName || "Model"}</span>
        </button>

        <div
          ref={settingsSectionRef}
          className={`sidebar-section${settingsExpanded ? " is-expanded" : ""}`}
        >
          <button
            type="button"
            className={`section-toggle${settingsExpanded ? " is-active" : ""}`}
            aria-expanded={settingsExpanded}
            aria-haspopup="menu"
            onClick={() => {
              if (settingsExpanded) {
                collapseSettings();
                return;
              }
              setBrandMenuOpen(false);
              onCloseDrawer();
              setSettingsExpanded(true);
            }}
          >
            <SettingsIcon className="sidebar-icon" />
            <span>Settings</span>
            <ChevronIcon className="section-chevron" />
          </button>
          {settingsExpanded && (
            <div
              className="sidebar-section-body sidebar-settings-menu"
              role="menu"
              aria-label="Settings"
              style={settingsMenuMaxHeight ? { maxHeight: settingsMenuMaxHeight } : undefined}
            >
              <button
                ref={skillBtnRef}
                type="button"
                className={`sidebar-menu-btn${drawer === "skill" ? " is-active" : ""}`}
                aria-expanded={drawer === "skill"}
                aria-haspopup="dialog"
                onClick={() => toggleDrawer("skill")}
                disabled={!activeTask}
              >
                <SkillIcon className="sidebar-icon" />
                <span>Skill ({skills.length})</span>
              </button>
              <button
                ref={mcpBtnRef}
                type="button"
                className={`sidebar-menu-btn${drawer === "mcp" ? " is-active" : ""}`}
                aria-expanded={drawer === "mcp"}
                aria-haspopup="dialog"
                onClick={() => toggleDrawer("mcp")}
                disabled={!activeTask}
              >
                <McpIcon className="sidebar-icon" />
                <span>MCP ({mcpServers.length})</span>
              </button>
              <label className="sidebar-menu-btn settings-toggle">
                <GuardrailIcon className="sidebar-icon" />
                <span>Guardrail</span>
                <input
                  type="checkbox"
                  checked={activeTask?.guardrail_enabled ?? false}
                  disabled={!activeTask}
                  onChange={(e) => {
                    if (!activeTask) return;
                    const enabled = e.target.checked;
                    void (async () => {
                      try {
                        await onPatchTask(activeTask.id, {
                          guardrail_enabled: enabled,
                        });
                      } finally {
                        handleSettingApplied();
                      }
                    })();
                  }}
                />
              </label>
              <label className="sidebar-menu-btn settings-toggle">
                <MemoryIcon className="sidebar-icon" />
                <span>Memory</span>
                <input
                  type="checkbox"
                  checked={activeTask?.memory_enabled ?? false}
                  disabled={!activeTask}
                  onChange={(e) => {
                    if (!activeTask) return;
                    const enabled = e.target.checked;
                    void (async () => {
                      try {
                        await onPatchTask(activeTask.id, {
                          memory_enabled: enabled,
                        });
                      } finally {
                        handleSettingApplied();
                      }
                    })();
                  }}
                />
              </label>
              <button
                ref={appearanceBtnRef}
                type="button"
                className={`sidebar-menu-btn${drawer === "appearance" ? " is-active" : ""}`}
                aria-expanded={drawer === "appearance"}
                aria-haspopup="dialog"
                onClick={() => toggleDrawer("appearance")}
              >
                <AppearanceIcon className="sidebar-icon" />
                <span>Appearance ({themeToLabel(theme)})</span>
              </button>
            </div>
          )}
        </div>

        {onSidebarResizeStart && (
          <div
            className={`sidebar-resizer${sidebarResizing ? " is-active" : ""}`}
            role="separator"
            aria-orientation="vertical"
            aria-label="Resize task panel"
            title="Drag to resize · double-click to reset"
            onPointerDown={onSidebarResizeStart}
            onDoubleClick={onSidebarResizeReset}
          />
        )}
      </aside>

      {drawer === "skill" && config && activeTask && (
        <ConfigDrawer
          title="Skill"
          options={config.skills}
          selected={skills}
          anchorEl={skillBtnRef.current}
          onChange={(next) => activeTask && onPatchTask(activeTask.id, { skills: next })}
          onClose={handleDrawerClose}
        />
      )}
      {drawer === "mcp" && config && activeTask && (
        <ConfigDrawer
          title="MCP"
          options={config.mcp_servers}
          selected={mcpServers}
          anchorEl={mcpBtnRef.current}
          onChange={(next) => activeTask && onPatchTask(activeTask.id, { mcp_servers: next })}
          onClose={handleDrawerClose}
        />
      )}
      {drawer === "model" && config && activeTask && (
        <ConfigDrawer
          title="Model"
          options={modelOptions}
          selected={modelName ? [modelName] : []}
          mode="single"
          anchorEl={modelBtnRef.current}
          onChange={(next) =>
            activeTask && next[0] && onPatchTask(activeTask.id, { model_name: next[0] })
          }
          onClose={onCloseDrawer}
        />
      )}
      {drawer === "appearance" && (
        <ConfigDrawer
          title="Appearance"
          options={[...THEME_OPTIONS]}
          selected={[themeToLabel(theme)]}
          mode="single"
          anchorEl={appearanceBtnRef.current}
          onChange={(next) => {
            if (next[0]) setTheme(labelToTheme(next[0]));
          }}
          onClose={handleDrawerClose}
        />
      )}

    </>
  );
}
