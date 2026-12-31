# Kubernetes Pod 频繁 OOMKilled 排查手册

## 告警名称

- **告警名**: `PodOOMKilledFrequent`
- **告警级别**: 警告
- **触发条件**: 同一 Deployment 下的 Pod 在 15 分钟内因 OOMKilled 重启次数超过 3 次

## 问题描述

当容器内存使用量超过 `resources.limits.memory` 时，内核 OOM Killer 会终止容器进程，
Kubernetes 随后按重启策略重新拉起 Pod，形成 CrashLoopBackOff。
OOMKilled 会中断正在处理的请求，并可能导致消息重复消费。

## 常见原因

1. Java/Go 应用堆内存上限未根据容器 limit 正确设置，导致堆外内存与堆叠加超限。
2. 批处理任务一次性加载大量数据到内存，例如未分页的导出任务。
3. 内存泄漏，GC 后 RSS 持续阶梯式上涨。
4. 节点内存压力大，Pod 被驱逐前发生本地 OOM。

## 排查步骤

### 步骤 1：确认容器终止原因

执行 `kubectl describe pod <pod-name> -n <namespace>`，查看
`Last State: Terminated` 中的 `Reason: OOMKilled` 与 `Exit Code: 137`。

### 步骤 2：查看内存使用趋势

执行 `kubectl top pod -n <namespace>` 查看当前内存，并在监控面板查询
`container_memory_working_set_bytes` 与 `container_spec_memory_limit_bytes` 的比值，
确认重启前是否持续逼近 limit。

### 步骤 3：分析 GC 与堆外内存

若是 JVM 应用，确认启动参数中 `-Xmx` 与容器 limit 的关系：
建议 `-Xmx` 设置为容器 limit 的 70% 左右，为元空间、线程栈和直接内存留出余量。
查看 GC 日志中的 Full GC 频率与老年代占用。

### 步骤 4：检查批处理与泄漏

检查最近是否有发布引入了未分页的查询或大对象缓存；
对比多次重启之间的内存曲线，若每次 GC 后最低点逐步升高，优先怀疑内存泄漏，
可在预发环境使用 heap dump 或 pprof 分析。

## 处置方案

1. 短期：将 Deployment 的内存 limit 提高一档，并同步调整 JVM `-Xmx`，先恢复服务可用性。
2. 对批处理任务增加分页与流式处理，限制单批数据量。
3. 修复内存泄漏后发布，并观察至少 24 小时的内存曲线。
4. 配置内存使用率 80% 的预警阈值，提前发现增长趋势。

## 验证方式

- 执行 `kubectl get pod -n <namespace>`，确认 Pod 重启次数 24 小时内不再增加。
- 监控面板 `container_memory_working_set_bytes` 稳定在 limit 的 75% 以下。
- 压测回放业务流量，确认 GC 老年代占用稳定且无持续增长。
