/*
 * Copyright 2023-2024 the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.springframework.ai.vectorstore.sqlserver;

import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Types;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.json.JsonMapper;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import org.springframework.ai.document.Document;
import org.springframework.ai.document.DocumentMetadata;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.embedding.EmbeddingOptions;
import org.springframework.ai.observation.conventions.VectorStoreProvider;
import org.springframework.ai.observation.conventions.VectorStoreSimilarityMetric;
import org.springframework.ai.util.JacksonUtils;
import org.springframework.ai.vectorstore.AbstractVectorStoreBuilder;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.filter.Filter;
import org.springframework.ai.vectorstore.filter.FilterExpressionConverter;
import org.springframework.ai.vectorstore.observation.AbstractObservationVectorStore;
import org.springframework.ai.vectorstore.observation.VectorStoreObservationContext;
import org.springframework.beans.factory.InitializingBean;
import org.springframework.jdbc.core.BatchPreparedStatementSetter;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.core.RowMapper;
import org.springframework.util.Assert;
import org.springframework.util.StringUtils;

/**
 * SQL Server-based vector store implementation using the native VECTOR data type.
 *
 * <p>
 * This implementation uses SQL Server 2025's native vector support including:
 * <ul>
 *   <li>VECTOR data type for storing embeddings</li>
 *   <li>VECTOR_DISTANCE function for similarity calculations</li>
 *   <li>JSON_VALUE function for metadata filtering</li>
 * </ul>
 *
 * <p>
 * Features:
 * <ul>
 *   <li>Automatic schema initialization with configurable table creation</li>
 *   <li>Support for different distance metrics: Cosine, Euclidean, and Dot Product</li>
 *   <li>Metadata filtering using JSON path expressions</li>
 *   <li>Configurable similarity thresholds for search results</li>
 *   <li>Batch processing support for document operations</li>
 * </ul>
 *
 * <p>
 * Basic usage example:
 * <pre>{@code
 * SqlServerVectorStore vectorStore = SqlServerVectorStore.builder(jdbcTemplate, embeddingModel)
 *     .tableName("my_vectors")
 *     .dimensions(1536)
 *     .distanceType(DistanceType.COSINE)
 *     .initializeSchema(true)
 *     .build();
 *
 * // Add documents
 * vectorStore.add(List.of(
 *     new Document("content1", Map.of("key1", "value1")),
 *     new Document("content2", Map.of("key2", "value2"))
 * ));
 *
 * // Search with filters
 * List<Document> results = vectorStore.similaritySearch(
 *     SearchRequest.query("search text")
 *         .withTopK(5)
 *         .withSimilarityThreshold(0.7)
 *         .withFilterExpression("key1 == 'value1'")
 * );
 * }</pre>
 *
 * <p>
 * Database Requirements:
 * <ul>
 *   <li>SQL Server 2025 (17.x) or later with vector support</li>
 *   <li>Azure SQL Database or Azure SQL Managed Instance</li>
 * </ul>
 *
 * @author HyeonJun Choi
 * @since 1.0.0
 * @see <a href="https://learn.microsoft.com/sql/t-sql/data-types/vector-data-type">SQL Server Vector Data Type</a>
 * @see <a href="https://learn.microsoft.com/sql/t-sql/functions/vector-distance-transact-sql">VECTOR_DISTANCE Function</a>
 */
public class SqlServerVectorStore extends AbstractObservationVectorStore implements InitializingBean {

	private static final Logger logger = LoggerFactory.getLogger(SqlServerVectorStore.class);

	public static final int DEFAULT_DIMENSIONS = 1536;

	public static final String DEFAULT_TABLE_NAME = "vector_store";

	public static final String DEFAULT_SCHEMA_NAME = "dbo";

	private static final Map<DistanceType, VectorStoreSimilarityMetric> SIMILARITY_TYPE_MAPPING = Map.of(
			DistanceType.COSINE, VectorStoreSimilarityMetric.COSINE,
			DistanceType.EUCLIDEAN, VectorStoreSimilarityMetric.EUCLIDEAN,
			DistanceType.DOT, VectorStoreSimilarityMetric.DOT);

	private final FilterExpressionConverter filterExpressionConverter;

	private final JdbcTemplate jdbcTemplate;

	private final String schemaName;

	private final String tableName;

	private final int dimensions;

	private final DistanceType distanceType;

	private final boolean initializeSchema;

	private final boolean removeExistingVectorStoreTable;

	private final ObjectMapper objectMapper;

	private final DocumentRowMapper documentRowMapper;

	/**
	 * Protected constructor that accepts a builder instance.
	 * @param builder the configured builder instance
	 */
	protected SqlServerVectorStore(Builder builder) {
		super(builder);

		Assert.notNull(builder.jdbcTemplate, "JdbcTemplate must not be null");

		this.jdbcTemplate = builder.jdbcTemplate;
		this.schemaName = builder.schemaName;
		this.tableName = builder.tableName;
		this.dimensions = builder.dimensions;
		this.distanceType = builder.distanceType;
		this.initializeSchema = builder.initializeSchema;
		this.removeExistingVectorStoreTable = builder.removeExistingVectorStoreTable;
		this.filterExpressionConverter = new SqlServerFilterExpressionConverter();
		this.objectMapper = JsonMapper.builder().addModules(JacksonUtils.instantiateAvailableModules()).build();
		this.documentRowMapper = new DocumentRowMapper(this.objectMapper, this.distanceType);
	}

	/**
	 * Creates a new builder instance for SqlServerVectorStore.
	 * @param jdbcTemplate the JdbcTemplate for database operations
	 * @param embeddingModel the embedding model for vector generation
	 * @return a new builder instance
	 */
	public static Builder builder(JdbcTemplate jdbcTemplate, EmbeddingModel embeddingModel) {
		return new Builder(jdbcTemplate, embeddingModel);
	}

	@Override
	public void doAdd(List<Document> documents) {
		List<float[]> embeddings = this.embeddingModel.embed(documents, EmbeddingOptions.builder().build(),
				this.batchingStrategy);

		String sql = String.format("""
				MERGE INTO %s AS target
				USING (VALUES (?, ?, ?, CAST(? AS VECTOR(%d)))) AS source (id, content, metadata, embedding)
				ON target.id = source.id
				WHEN MATCHED THEN
				    UPDATE SET content = source.content, metadata = source.metadata, embedding = source.embedding
				WHEN NOT MATCHED THEN
				    INSERT (id, content, metadata, embedding) VALUES (source.id, source.content, source.metadata, source.embedding);
				""", getFullyQualifiedTableName(), this.dimensions);

		this.jdbcTemplate.batchUpdate(sql, new BatchPreparedStatementSetter() {
			@Override
			public void setValues(PreparedStatement ps, int i) throws SQLException {
				Document document = documents.get(i);
				String id = document.getId();
				String content = document.getText();
				String metadata = toJson(document.getMetadata());
				String embedding = toVectorString(embeddings.get(i));

				ps.setString(1, id);
				ps.setString(2, content);
				ps.setString(3, metadata);
				ps.setString(4, embedding);
			}

			@Override
			public int getBatchSize() {
				return documents.size();
			}
		});
	}

	@Override
	public void doDelete(List<String> idList) {
		String sql = String.format("DELETE FROM %s WHERE id = ?", getFullyQualifiedTableName());

		this.jdbcTemplate.batchUpdate(sql, new BatchPreparedStatementSetter() {
			@Override
			public void setValues(PreparedStatement ps, int i) throws SQLException {
				ps.setString(1, idList.get(i));
			}

			@Override
			public int getBatchSize() {
				return idList.size();
			}
		});
	}

	@Override
	protected void doDelete(Filter.Expression filterExpression) {
		Assert.notNull(filterExpression, "Filter expression must not be null");

		String nativeFilterExpression = this.filterExpressionConverter.convertExpression(filterExpression);
		String sql = String.format("DELETE FROM %s WHERE %s", getFullyQualifiedTableName(), nativeFilterExpression);

		logger.debug("Executing delete with filter: {}", sql);

		int deletedCount = this.jdbcTemplate.update(sql);
		logger.debug("Deleted {} documents matching filter expression", deletedCount);
	}

	@Override
	public List<Document> doSimilaritySearch(SearchRequest request) {
		String nativeFilterExpression = (request.getFilterExpression() != null)
				? this.filterExpressionConverter.convertExpression(request.getFilterExpression()) : "";

		String filterClause = "";
		if (StringUtils.hasText(nativeFilterExpression)) {
			filterClause = " AND " + nativeFilterExpression;
		}

		float[] queryEmbedding = this.embeddingModel.embed(request.getQuery());
		String queryVector = toVectorString(queryEmbedding);

		// Calculate distance threshold from similarity threshold
		// For cosine: distance = 1 - similarity (range [0, 2])
		// For euclidean: no direct conversion, use large value
		// For dot: smaller is more similar
		double distanceThreshold = calculateDistanceThreshold(request.getSimilarityThreshold());

		String sql = String.format("""
				SELECT TOP %d id, content, metadata,
				       VECTOR_DISTANCE('%s', embedding, CAST('%s' AS VECTOR(%d))) AS distance
				FROM %s
				WHERE VECTOR_DISTANCE('%s', embedding, CAST('%s' AS VECTOR(%d))) <= %f%s
				ORDER BY distance ASC
				""",
				request.getTopK(),
				this.distanceType.getValue(),
				queryVector,
				this.dimensions,
				getFullyQualifiedTableName(),
				this.distanceType.getValue(),
				queryVector,
				this.dimensions,
				distanceThreshold,
				filterClause);

		logger.debug("Executing similarity search: {}", sql);

		return this.jdbcTemplate.query(sql, this.documentRowMapper);
	}

	@Override
	public void afterPropertiesSet() {
		if (!this.initializeSchema) {
			logger.debug("Skipping schema initialization for table: {}", getFullyQualifiedTableName());
			return;
		}

		logger.info("Initializing SQL Server Vector Store schema for table: {}", getFullyQualifiedTableName());

		// Create schema if not exists
		this.jdbcTemplate.execute(String.format("""
				IF NOT EXISTS (SELECT * FROM sys.schemas WHERE name = '%s')
				BEGIN
				    EXEC('CREATE SCHEMA %s')
				END
				""", this.schemaName, this.schemaName));

		// Remove existing table if requested
		if (this.removeExistingVectorStoreTable) {
			this.jdbcTemplate.execute(String.format("""
					IF OBJECT_ID('%s', 'U') IS NOT NULL
					    DROP TABLE %s
					""", getFullyQualifiedTableName(), getFullyQualifiedTableName()));
		}

		// Create vector store table
		this.jdbcTemplate.execute(String.format("""
				IF OBJECT_ID('%s', 'U') IS NULL
				BEGIN
				    CREATE TABLE %s (
				        id NVARCHAR(36) NOT NULL PRIMARY KEY,
				        content NVARCHAR(MAX),
				        metadata NVARCHAR(MAX),
				        embedding VECTOR(%d)
				    )
				END
				""", getFullyQualifiedTableName(), getFullyQualifiedTableName(), this.dimensions));

		logger.info("SQL Server Vector Store schema initialized successfully");
	}

	@Override
	public VectorStoreObservationContext.Builder createObservationContextBuilder(String operationName) {
		return VectorStoreObservationContext.builder(VectorStoreProvider.PG_VECTOR.value(), operationName)
				.collectionName(this.tableName)
				.dimensions(this.dimensions)
				.namespace(this.schemaName)
				.similarityMetric(getSimilarityMetric());
	}

	@Override
	public <T> Optional<T> getNativeClient() {
		@SuppressWarnings("unchecked")
		T client = (T) this.jdbcTemplate;
		return Optional.of(client);
	}

	/**
	 * Returns the fully qualified table name including schema.
	 */
	private String getFullyQualifiedTableName() {
		return this.schemaName + "." + this.tableName;
	}

	/**
	 * Converts a map to JSON string.
	 */
	private String toJson(Map<String, Object> map) {
		try {
			return this.objectMapper.writeValueAsString(map);
		}
		catch (JsonProcessingException e) {
			throw new RuntimeException("Failed to convert metadata to JSON", e);
		}
	}

	/**
	 * Converts a float array to SQL Server vector string format.
	 * SQL Server expects vectors as JSON arrays: '[1.0, 2.0, 3.0]'
	 */
	private String toVectorString(float[] embedding) {
		StringBuilder sb = new StringBuilder("[");
		for (int i = 0; i < embedding.length; i++) {
			sb.append(embedding[i]);
			if (i < embedding.length - 1) {
				sb.append(",");
			}
		}
		sb.append("]");
		return sb.toString();
	}

	/**
	 * Calculates the distance threshold from similarity threshold based on distance type.
	 */
	private double calculateDistanceThreshold(double similarityThreshold) {
		return switch (this.distanceType) {
			case COSINE -> 1.0 - similarityThreshold; // cosine distance range [0, 2]
			case EUCLIDEAN -> similarityThreshold == 0 ? Double.MAX_VALUE : (1.0 - similarityThreshold) * 10;
			case DOT -> -similarityThreshold; // dot product: smaller (more negative) is more similar
		};
	}

	/**
	 * Returns the similarity metric string for observation context.
	 */
	private String getSimilarityMetric() {
		if (!SIMILARITY_TYPE_MAPPING.containsKey(this.distanceType)) {
			return this.distanceType.name();
		}
		return SIMILARITY_TYPE_MAPPING.get(this.distanceType).value();
	}

	/**
	 * Distance types supported by SQL Server VECTOR_DISTANCE function.
	 */
	public enum DistanceType {

		/**
		 * Cosine (angular) distance. Range: [0, 2].
		 * 0 = identical vectors, 2 = opposing vectors.
		 */
		COSINE("cosine"),

		/**
		 * Euclidean (L2) distance. Range: [0, +∞].
		 * 0 = identical vectors.
		 */
		EUCLIDEAN("euclidean"),

		/**
		 * Dot product-based distance (negative dot product). Range: [-∞, +∞].
		 * Smaller numbers indicate more similar vectors.
		 */
		DOT("dot");

		private final String value;

		DistanceType(String value) {
			this.value = value;
		}

		public String getValue() {
			return this.value;
		}

	}

	/**
	 * Row mapper for converting SQL result sets to Document objects.
	 */
	private static class DocumentRowMapper implements RowMapper<Document> {

		private static final String COLUMN_ID = "id";
		private static final String COLUMN_CONTENT = "content";
		private static final String COLUMN_METADATA = "metadata";
		private static final String COLUMN_DISTANCE = "distance";

		private final ObjectMapper objectMapper;
		private final DistanceType distanceType;

		DocumentRowMapper(ObjectMapper objectMapper, DistanceType distanceType) {
			this.objectMapper = objectMapper;
			this.distanceType = distanceType;
		}

		@Override
		public Document mapRow(ResultSet rs, int rowNum) throws SQLException {
			String id = rs.getString(COLUMN_ID);
			String content = rs.getString(COLUMN_CONTENT);
			String metadataJson = rs.getString(COLUMN_METADATA);
			double distance = rs.getDouble(COLUMN_DISTANCE);

			Map<String, Object> metadata = parseMetadata(metadataJson);
			metadata.put(DocumentMetadata.DISTANCE.value(), distance);

			double score = calculateScore(distance);

			return Document.builder()
					.id(id)
					.text(content)
					.metadata(metadata)
					.score(score)
					.build();
		}

		@SuppressWarnings("unchecked")
		private Map<String, Object> parseMetadata(String json) {
			if (!StringUtils.hasText(json)) {
				return new java.util.HashMap<>();
			}
			try {
				return this.objectMapper.readValue(json, Map.class);
			}
			catch (JsonProcessingException e) {
				throw new RuntimeException("Failed to parse metadata JSON", e);
			}
		}

		/**
		 * Calculates similarity score from distance based on distance type.
		 */
		private double calculateScore(double distance) {
			return switch (this.distanceType) {
				case COSINE -> 1.0 - distance; // cosine: score = 1 - distance
				case EUCLIDEAN -> 1.0 / (1.0 + distance); // euclidean: normalize to [0, 1]
				case DOT -> -distance; // dot: negate to get similarity
			};
		}

	}

	/**
	 * Builder class for creating {@link SqlServerVectorStore} instances.
	 */
	public static class Builder extends AbstractVectorStoreBuilder<Builder> {

		private final JdbcTemplate jdbcTemplate;

		private String schemaName = DEFAULT_SCHEMA_NAME;

		private String tableName = DEFAULT_TABLE_NAME;

		private int dimensions = DEFAULT_DIMENSIONS;

		private DistanceType distanceType = DistanceType.COSINE;

		private boolean initializeSchema = false;

		private boolean removeExistingVectorStoreTable = false;

		/**
		 * Creates a new builder with required dependencies.
		 * @param jdbcTemplate the JdbcTemplate for database operations
		 * @param embeddingModel the embedding model for vector generation
		 */
		private Builder(JdbcTemplate jdbcTemplate, EmbeddingModel embeddingModel) {
			super(embeddingModel);
			Assert.notNull(jdbcTemplate, "JdbcTemplate must not be null");
			this.jdbcTemplate = jdbcTemplate;
		}

		/**
		 * Sets the database schema name.
		 * @param schemaName the schema name (default: "dbo")
		 * @return the builder instance
		 */
		public Builder schemaName(String schemaName) {
			if (StringUtils.hasText(schemaName)) {
				this.schemaName = schemaName;
			}
			return this;
		}

		/**
		 * Sets the table name for vector storage.
		 * @param tableName the table name (default: "vector_store")
		 * @return the builder instance
		 */
		public Builder tableName(String tableName) {
			if (StringUtils.hasText(tableName)) {
				this.tableName = tableName;
			}
			return this;
		}

		/**
		 * Sets the number of dimensions for vectors.
		 * @param dimensions the number of dimensions (default: 1536)
		 * @return the builder instance
		 */
		public Builder dimensions(int dimensions) {
			Assert.isTrue(dimensions > 0 && dimensions <= 1998,
					"Dimensions must be between 1 and 1998 for SQL Server");
			this.dimensions = dimensions;
			return this;
		}

		/**
		 * Sets the distance type for similarity calculations.
		 * @param distanceType the distance type (default: COSINE)
		 * @return the builder instance
		 */
		public Builder distanceType(DistanceType distanceType) {
			Assert.notNull(distanceType, "Distance type must not be null");
			this.distanceType = distanceType;
			return this;
		}

		/**
		 * Sets whether to initialize the database schema on startup.
		 * @param initializeSchema true to initialize schema (default: false)
		 * @return the builder instance
		 */
		public Builder initializeSchema(boolean initializeSchema) {
			this.initializeSchema = initializeSchema;
			return this;
		}

		/**
		 * Sets whether to remove existing vector store table before initialization.
		 * @param removeExistingVectorStoreTable true to remove existing table (default: false)
		 * @return the builder instance
		 */
		public Builder removeExistingVectorStoreTable(boolean removeExistingVectorStoreTable) {
			this.removeExistingVectorStoreTable = removeExistingVectorStoreTable;
			return this;
		}

		@Override
		public SqlServerVectorStore build() {
			return new SqlServerVectorStore(this);
		}

	}

}
