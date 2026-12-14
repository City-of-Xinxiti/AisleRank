import java.nio.file.Files;
import java.nio.file.Path;
import org.apache.flink.configuration.Configuration;
import org.apache.flink.streaming.api.environment.StreamExecutionEnvironment;
import org.apache.flink.table.api.bridge.java.StreamTableEnvironment;

public class Hourly {
    public static void main(String[] args) throws Exception {
        Configuration config = new Configuration();
        config.setString("rest.bind-address", "127.0.0.1");
        config.setString("rest.address", "127.0.0.1");
        config.setString("rest.bind-port", "8081");
        config.setString("taskmanager.bind-host", "127.0.0.1");
        config.setString("jobmanager.bind-host", "127.0.0.1");
        config.setString("taskmanager.memory.managed.size", "128m");
        var env = StreamExecutionEnvironment.createLocalEnvironmentWithWebUI(config);
        env.setParallelism(1);
        env.enableCheckpointing(30000);
        env.getCheckpointConfig().setCheckpointStorage(Path.of("checkpoints").toAbsolutePath().toUri().toString());
        var tables = StreamTableEnvironment.create(env);
        tables.getConfig().setIdleStateRetention(java.time.Duration.ofHours(8));
        var sql = Files.readString(Path.of(args[0])).replace("kafka:9092", "127.0.0.1:9092");
        for (String part : sql.split(";")) {
            String statement = part.replaceAll("(?m)^--.*$", "").strip();
            if (statement.startsWith("SET ")) {
                tables.getConfig().setLocalTimeZone(java.time.ZoneOffset.UTC);
            } else if (!statement.isEmpty()) {
                tables.executeSql(statement).await();
            }
        }
    }
}
