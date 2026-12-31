# 订单服务 Redis 缓存雪崩与热 Key 处理方案

## 告警名称

- **告警名**: `RedisCacheHotKey`
- **告警级别**: 警告
- **触发条件**: 单个 Key 的 QPS 持续 1 分钟超过 20000，或 Redis 实例 CPU 使用率超过 85%

## 问题描述

订单详情接口使用 Redis 缓存商品与订单快照。促销活动期间，某一个热门商品 Key 的访问量
会集中到单个 Redis 分片，打满该分片 CPU，进而影响同一分片上的其他业务 Key。
若大量 Key 同时过期，请求会瞬间穿透到数据库，形成缓存雪崩。

## 常见原因

1. 秒杀商品对应的缓存 Key 未做本地缓存或分片，形成单 Key 热点。
2. 批量预热缓存时设置了相同的过期时间，导致同一时刻集中失效。
3. 缓存击穿后大量并发请求同时回源数据库重建缓存。
4. 大 Key 序列化缓慢，例如缓存了整个商品列表。

## 排查步骤

### 步骤 1：定位热 Key

执行 `redis-cli --hotkeys`（需开启 LFU 淘汰策略）或使用 `redis-cli --bigkeys`，
确认 QPS 最高的 Key；也可以通过 `redis-cli monitor` 短时间采样后统计 Key 出现频率。

### 步骤 2：查看慢查询

执行 `redis-cli slowlog get 10`，确认是否存在 `HGETALL`、`KEYS` 等慢命令。
大 Key 的读取会导致单线程阻塞。

### 步骤 3：检查过期策略与 key TTL

执行 `redis-cli info keyspace` 与 `redis-cli ttl <key>`，
抽样检查同批预热 Key 的 TTL 是否一致，判断是否存在集中过期风险。

### 步骤 4：查看淘汰与命中率指标

查看 `info stats` 中的 `keyspace_hits`、`keyspace_misses` 与 `evicted_keys`，
确认是否发生内存淘汰导致频繁未命中。

## 处置方案

1. 对热 Key 增加本地缓存（如 Caffeine）并设置较短的本地 TTL，降低 Redis 单分片压力。
2. 将大 Key 拆分为多个小 Key 或改为 Hash 字段按需读取；对批量预热 Key 的 TTL 增加随机抖动。
3. 对热点数据使用互斥锁或逻辑过期防止缓存击穿，避免大量请求同时回源。
4. 扩容 Redis 集群并启用读写分离，将热 Key 迁移到独立分片。

## 验证方式

- 执行 `redis-cli --hotkeys`，确认目标 Key 的访问频率回落，实例 CPU 使用率低于 60%。
- 监控面板确认缓存命中率恢复到 95% 以上，`evicted_keys` 不再增长。
- 对订单详情接口进行压测，确认 P99 耗时稳定且数据库 QPS 未出现尖峰。
