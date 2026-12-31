# 核心交易数据库连接池耗尽处理方案

## 告警名称

- **告警名**: `DatabaseConnectionPoolExhausted`
- **告警级别**: 严重
- **触发条件**: 核心交易库连接池活跃连接占比持续 3 分钟超过 95%，或获取连接等待超时次数每分钟超过 50 次

## 问题描述

应用通过 HikariCP 连接池访问 PostgreSQL 集群。连接池耗尽时，业务线程在 `getConnection`
处阻塞直至超时，表现为接口大面积 500 或 `Connection is not available, request timed out` 错误。
连接池耗尽往往不是数据库本身故障，而是应用侧连接泄漏或慢事务占满连接的信号。

## 常见原因

1. 代码路径在异常分支遗漏关闭连接或事务，导致连接泄漏。
2. 大事务长时间持有连接，例如批量对账任务未分页提交。
3. 慢查询导致 SQL 执行时间过长，占满全部连接。
4. 数据库端连接数上限被其他服务抢占，可用连接减少。

## 排查步骤

### 步骤 1：查看连接池指标

在监控面板查看 `hikaricp_connections_active`、`hikaricp_connections_pending` 与
`hikaricp_connections_timeout_total` 三个指标的变化趋势，确认是活跃连接高还是等待线程高。

### 步骤 2：查询数据库当前会话

在只读节点执行以下 SQL，按状态和等待事件统计连接分布：

```sql
select state, wait_event_type, wait_event, count(*)
from pg_stat_activity
where datname = 'trade_db'
group by 1, 2, 3
order by 4 desc;
```

再筛选执行时间超过 30 秒的会话：

```sql
select pid, usename, application_name, now() - query_start as duration, query
from pg_stat_activity
where datname = 'trade_db' and state = 'active' and query_start < now() - interval '30 seconds'
order by duration desc;
```

### 步骤 3：定位慢 SQL 与锁等待

检查 `pg_stat_activity` 中 `wait_event_type = 'Lock'` 的会话，确认是否因 `alter table` 或
长事务持有行锁导致事务排队。必要时对慢 SQL 执行 `explain (analyze, buffers)`。

### 步骤 4：排查连接泄漏

在应用日志中检索 `connection leak` 与 `HikariPool` 告警；
将连接池 `leakDetectionThreshold` 临时调低到 5000 毫秒，获取泄漏连接的调用栈。

## 处置方案

1. 对占用时间最长的慢会话，在确认业务影响后执行 `select pg_terminate_backend(pid)` 释放连接。
2. 修复连接泄漏代码路径，确保 try-with-resources 或 finally 中释放连接。
3. 将大事务拆分为固定批量的分页提交，单批不超过 500 行。
4. 为交易库创建独立的连接角色与连接数配额，避免被其他服务抢占。

## 验证方式

- 监控面板中 `hikaricp_connections_pending` 回落到 0，`hikaricp_connections_timeout_total` 不再增长。
- 执行 `select count(*) from pg_stat_activity where datname = 'trade_db'`，确认连接数低于连接池上限的 70%。
- 使用压测脚本回放核心下单接口，确认 P99 耗时恢复到基线水平。
