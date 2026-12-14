'use strict';

const { contextBridge, ipcRenderer } = require('electron');

// Deliberately expose only the operations the review-first local workspace
// needs. Do not expose ipcRenderer, Node modules, shell access, or a generic
// file-path API to the web UI.
contextBridge.exposeInMainWorld('cnnbuddyDesktop', Object.freeze({
  browser: Object.freeze({
    open: (url) => ipcRenderer.invoke('browser:open', url),
    close: () => ipcRenderer.invoke('browser:close'),
    status: () => ipcRenderer.invoke('browser:status'),
    navigate: (url) => ipcRenderer.invoke('browser:navigate', url),
    back: () => ipcRenderer.invoke('browser:back'),
    forward: () => ipcRenderer.invoke('browser:forward'),
    inspect: () => ipcRenderer.invoke('browser:inspect'),
    inspectForAgent: (provider) => ipcRenderer.invoke('browser:inspect-for-agent', provider),
    controlsForAgent: (provider) => ipcRenderer.invoke('browser:controls-for-agent', provider),
    click: (index) => ipcRenderer.invoke('browser:click', index),
    fill: (index, value) => ipcRenderer.invoke('browser:fill', index, value),
    submit: (formIndex) => ipcRenderer.invoke('browser:submit', formIndex),
  }),
  workspace: Object.freeze({
    chooseFolder: () => ipcRenderer.invoke('workspace:choose-folder'),
    closeFolder: () => ipcRenderer.invoke('workspace:close-folder'),
    listFiles: () => ipcRenderer.invoke('workspace:list-files'),
    listUndoHistory: () => ipcRenderer.invoke('workspace:list-undo-history'),
    readFile: (relativePath) => ipcRenderer.invoke('workspace:read-file', relativePath),
    applyFileChange: (proposal) => ipcRenderer.invoke('workspace:apply-file-change', proposal),
    undoFileChange: (undoId) => ipcRenderer.invoke('workspace:undo-file-change', undoId),
    runCommand: (request) => ipcRenderer.invoke('workspace:run-command', request),
    cancelCommand: () => ipcRenderer.invoke('workspace:cancel-command'),
  }),
}));
