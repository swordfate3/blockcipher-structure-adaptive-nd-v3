# SPECK64/128 Eight and Nine Round Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax.

**Goal:** 复用六轮配置完成八轮和九轮的独立训练，并用保存的 TEST 判断实用区间。

**Architecture:** 配置负责绑定任务及运行身份，CLI 和 application 核对请求，报告读取封存轮数，训练路径继续使用现有实现。Windows 由已有原生 CLI 完成两次单任务。

**Tech Stack:** Python 3.12 本地静态及 guarded pytest，Windows Python 3.13，Git，SSH，SFTP。

**Spec:** [设计](../specs/2026-11-30-innovation1-speck64-frontier-design.md)

## 任务一 · 静态配方和合成验证

- [ ] 先补测试，覆盖新配方可加载、一项任务一个轮数、预算相同、八九轮互换 ID 或根会被拒、修改差分或第七轮被拒、保存报告标题与轮数一致。沿用已有合成 fit 以明确轮数传至加密器替身。运行确认 red。
- [ ] 在现有 SpeckRecipe 中定义 8/9 两份固定实例，六轮原配方与命令输出保持字节一致。config loader、official、estimate、launch checks 只认现有合法组合。新配置名包含 r8 和 r9。更新现有配置 inventory。
- [ ] 运行 guarded 创新1回归、Ruff、变更路径严格 mypy。比较六轮及既有入口静态 check，检查差异只含批准路径。

## 任务二 · 审查和两次运行

- [ ] 审查代码差异和操作路径，绑定源码、配方、Git 发布 ref 与两项已确认的远端根。
- [ ] 以创建租约发布新 ref，验证远端 ref SHA。开始两小时窗口，按次序跑 r8 和 r9，核对 native exit、CLI、资源、数据/模型与完整文件。两项各消耗一次启动额度。
- [ ] 比较六、八、九轮，依据保存的 ACC、BCE 和 DEV 曲线绘制报告。逐项核对置信区间，验证发布报告路径和 HTTP 字节。
