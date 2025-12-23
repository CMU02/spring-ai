import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.vectorstore.AbstractVectorStoreBuilder;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.ai.vectorstore.observation.AbstractObservationVectorStore;
import org.springframework.jdbc.core.JdbcTemplate;


public class SqlServerVectorStore extends AbstractObservationVectorStore {

	private static final Logger logger = LoggerFactory.getLogger(SqlServerVectorStore.class);

	private final JdbcTemplate jdbcTemplate;

	protected SqlServerVectorStore(Builder builder) {

	}

	public static class SqlServerVectorStoreBuilder extends AbstractVectorStoreBuilder<SqlServerVectorStore> {

		private final JdbcTemplate jdbcTemplate;
		private final EmbeddingModel embeddingModel;


		@Override
		public VectorStore build() {
			return new SqlServerVectorStore(this);
		}
	}
}

