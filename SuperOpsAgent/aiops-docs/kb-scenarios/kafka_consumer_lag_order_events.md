# Kafka 消费组消息积压排查指南

## 告警名称

- **告警名**: `KafkaConsumerLagHigh`
- **告警级别**: 严重
- **触发条件**: 订单事件消费组 `order-event-consumer` 的 consumer lag 持续 10 分钟超过 100000 条

## 问题描述

订单事件消费者处理速度低于生产速度时，分区 lag 会持续增长。
积压会导致下游对账、库存扣减和通知延迟，严重时触发客户端业务超时。
由于每个分区只能被同一个消费者组内的一个消费者实例消费，分区倾斜同样会放大积压。

## 常见原因

1. 消费者实例数少于分区数，导致部分分区无人消费。
2. 消费逻辑中调用了同步的第三方接口，单条消息处理耗时从 5ms 上升到 300ms。
3. 消费者发生频繁 rebalance，反复暂停消费。
4. 某个分区出现毒丸消息，消费线程反复重试并阻塞该分区。

## 排查步骤

### 步骤 1：查看消费组状态

执行 `kafka-consumer-groups.sh --bootstrap-server kafka-01:9092 --describe --group order-event-consumer`，
记录每个分区的 `CURRENT-OFFSET`、`LOG-END-OFFSET` 与 `LAG`，确认是全体分区积压还是单分区积压。

### 步骤 2：检查消费者实例与分区分配

在 `kafka-consumer-groups.sh --describe` 输出的 `CONSUMER-ID` 列统计活跃实例数，
与主题分区数比较；单分区积压且仅一个实例活跃时，优先怀疑 rebalance 或实例宕机。

### 步骤 3：采样消费耗时

在消费服务日志中检索 `consume_cost_ms` 字段的 P99 值；
若 P99 明显抬升，通过链路追踪定位耗时最高的下游调用，
重点检查 `inventory-client` 与 `notification-client` 的响应时间。

### 步骤 4：排查毒丸消息

查看消费者日志中的 `DeserializationException`、`RecordTooLargeException` 以及连续重试同一 offset 的记录。
必要时使用 `kafka-console-consumer.sh --partition N --offset M --max-messages 1` 拉取该条消息确认内容。

## 处置方案

1. 临时扩容消费者实例到与分区数一致，并确认每个分区都有活跃消费者。
2. 将消费逻辑中的同步第三方调用改为异步或批量调用，降低单条消息处理耗时。
3. 对毒丸消息启用死信主题：解析失败的消息投递到 `order-event-dlq` 后提交 offset。
4. 调整 `session.timeout.ms` 与 `max.poll.interval.ms`，避免批量拉取过大导致 rebalance。

## 验证方式

- 再次执行 `kafka-consumer-groups.sh --describe`，确认各分区 lag 持续下降并在 30 分钟内低于 1000。
- 在监控面板确认消费速率大于生产速率，且消费者实例数等于分区数。
- 发起一笔测试订单，确认对账消息在 5 秒内被消费完成。
